#include <NvInfer.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace nvinfer1;

struct Log : ILogger {
    void log(Severity s, const char* m) noexcept override { if (s <= Severity::kERROR) std::fprintf(stderr, "tensorrt: %s\n", m); }
};

__global__ void k_zero(const uint32_t* v, int64_t n, float* x) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[v[i] & 0xFFFFFFu] = 0.f;
}
__global__ void k_scatter(const uint32_t* v, int64_t n, float* x) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[v[i] & 0xFFFFFFu] = float(v[i] >> 24);
}

struct H {
    bool closed = false;
    Log log;
    IRuntime* rt = nullptr;
    ICudaEngine* eng = nullptr;
    IExecutionContext* ex = nullptr;
    cudaStream_t st = nullptr;
    int maxb = 1, ncams = 0, x = -1, preds = -1;
    std::vector<std::string> names;
    std::vector<bool> isin;
    std::vector<Dims> dims;
    std::vector<size_t> per;
    std::vector<void*> dev;
    std::vector<std::pair<int, int>> states;
    std::vector<std::vector<void*>> cam;
    std::vector<uint32_t*> dvox;
    std::vector<int64_t> prevn;
    uint32_t* hvox = nullptr;
    int64_t cap = 0;
    float* hpred = nullptr;
    cudaEvent_t e[4] = {nullptr, nullptr, nullptr, nullptr};
};

static void fail(char* err, int n, const char* m) { std::snprintf(err, n, "%s", m); }

extern "C" void oe_trt_close(void* p);

extern "C" void* oe_trt_open(const char* path, int ncams, int64_t cap, char* err, int errlen) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fail(err, errlen, "cannot read engine"); return nullptr; }
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto* h = new H();
    h->rt = createInferRuntime(h->log);
    h->eng = h->rt->deserializeCudaEngine(blob.data(), blob.size());
    if (!h->eng) { fail(err, errlen, "deserialize failed"); oe_trt_close(h); return nullptr; }
    h->ex = h->eng->createExecutionContext();
    if (!h->ex) { fail(err, errlen, "context failed"); oe_trt_close(h); return nullptr; }
    cudaStreamCreateWithFlags(&h->st, cudaStreamNonBlocking);
    int n = h->eng->getNbIOTensors();
    h->maxb = 1 << 30;
    for (int i = 0; i < n; i++) {
        const char* nm = h->eng->getIOTensorName(i);
        bool in = h->eng->getTensorIOMode(nm) == TensorIOMode::kINPUT;
        Dims d = h->eng->getTensorShape(nm);
        if (in) {
            Dims mx = h->eng->getProfileShape(nm, 0, OptProfileSelector::kMAX);
            h->maxb = std::min(h->maxb, (int)mx.d[0]);
            d = mx; d.d[0] = 1;
        }
        size_t p = 1;
        for (int k = 1; k < d.nbDims; k++) p *= (size_t)(d.d[k] < 0 ? 1 : d.d[k]);
        h->names.push_back(nm); h->isin.push_back(in); h->dims.push_back(d); h->per.push_back(p);
        if (!std::strcmp(nm, "x")) h->x = i;
        if (!std::strcmp(nm, "preds")) h->preds = i;
    }
    if (h->x < 0 || h->preds < 0) { fail(err, errlen, "no x/preds"); oe_trt_close(h); return nullptr; }
    for (int i = 0; i < n; i++) {
        if (!h->isin[i] || i == h->x) continue;
        for (int j = 0; j < n; j++) if (h->names[j] == h->names[i] + "_out") { h->states.push_back({i, j}); h->per[j] = h->per[i]; }
    }
    for (int i = 0; i < n; i++) if (h->isin[i]) h->ex->setInputShape(h->names[i].c_str(), h->dims[i]);
    Dims p = h->ex->getTensorShape("preds");
    size_t pp = 1;
    for (int k = 1; k < p.nbDims; k++) pp *= (size_t)p.d[k];
    h->per[h->preds] = pp;
    for (int i = 0; i < n; i++) {
        void* d = nullptr;
        size_t bytes = h->per[i] * 4 * (size_t)h->maxb;
        if (cudaMalloc(&d, bytes) != cudaSuccess || cudaMemset(d, 0, bytes) != cudaSuccess) { fail(err, errlen, "cudaMalloc batch"); oe_trt_close(h); return nullptr; }
        h->dev.push_back(d);
    }
    h->ncams = ncams;
    h->cam.resize(ncams);
    for (int c = 0; c < ncams; c++)
        for (auto& s : h->states) {
            void* d = nullptr;
            if (cudaMalloc(&d, h->per[s.first] * 4) != cudaSuccess) { fail(err, errlen, "cudaMalloc state"); oe_trt_close(h); return nullptr; }
            cudaMemset(d, 0, h->per[s.first] * 4);
            h->cam[c].push_back(d);
        }
    h->cap = cap;
    for (int k = 0; k < h->maxb; k++) {
        uint32_t* d = nullptr;
        if (cudaMalloc(&d, cap * 4) != cudaSuccess) { fail(err, errlen, "cudaMalloc vox"); oe_trt_close(h); return nullptr; }
        h->dvox.push_back(d); h->prevn.push_back(0);
    }
    if (cudaMallocHost(&h->hvox, cap * 4 * h->maxb) != cudaSuccess) { fail(err, errlen, "host vox"); oe_trt_close(h); return nullptr; }
    if (cudaMallocHost(&h->hpred, h->per[h->preds] * 4 * h->maxb) != cudaSuccess) { fail(err, errlen, "host preds"); oe_trt_close(h); return nullptr; }
    for (int i = 0; i < 4; i++) cudaEventCreate(&h->e[i]);
    if (cudaDeviceSynchronize() != cudaSuccess) { fail(err, errlen, "sync"); oe_trt_close(h); return nullptr; }
    return h;
}

extern "C" int oe_trt_maxb(void* p) { return ((H*)p)->maxb; }
extern "C" int64_t oe_trt_npred(void* p) { auto* h = (H*)p; return (int64_t)h->per[h->preds]; }
extern "C" int oe_trt_pred_cols(void* p) {
    auto* h = (H*)p;
    Dims d = h->ex->getTensorShape("preds");
    return d.nbDims > 0 ? (int)d.d[d.nbDims - 1] : 0;
}

extern "C" int64_t oe_trt_cap(void* p) { return ((H*)p)->cap; }

extern "C" int64_t oe_trt_nx(void* p) { auto* h = (H*)p; return (int64_t)h->per[h->x]; }

extern "C" int oe_trt_reset(void* p, int c) {
    auto* h = (H*)p;
    if (c < 0 || c >= h->ncams) return 2;
    for (size_t j = 0; j < h->states.size(); j++) cudaMemsetAsync(h->cam[c][j], 0, h->per[h->states[j].first] * 4, h->st);
    return cudaStreamSynchronize(h->st) == cudaSuccess ? 0 : 1;
}

extern "C" int oe_trt_run(void* p, int q, const int* cams, const uint32_t* const* vox, const int64_t* nnz, float* out, double* tms) {
    auto* h = (H*)p;
    if (q < 1 || q > h->maxb) return 20;
    for (int k = 0; k < q; k++) if (nnz[k] > h->cap || cams[k] < 0 || cams[k] >= h->ncams) return 21;
    auto t0 = std::chrono::steady_clock::now();
    cudaEventRecord(h->e[0], h->st);
    size_t xb = h->per[h->x];
    for (int k = 0; k < q; k++) {
        float* xs = (float*)h->dev[h->x] + k * xb;
        if (h->prevn[k] > 0) k_zero<<<int((h->prevn[k] + 255) / 256), 256, 0, h->st>>>(h->dvox[k], h->prevn[k], xs);
        if (nnz[k] > 0) {
            std::memcpy(h->hvox + k * h->cap, vox[k], nnz[k] * 4);
            cudaMemcpyAsync(h->dvox[k], h->hvox + k * h->cap, nnz[k] * 4, cudaMemcpyHostToDevice, h->st);
            k_scatter<<<int((nnz[k] + 255) / 256), 256, 0, h->st>>>(h->dvox[k], nnz[k], xs);
        }
        h->prevn[k] = nnz[k];
        for (size_t j = 0; j < h->states.size(); j++) {
            int i = h->states[j].first;
            size_t sb = h->per[i] * 4;
            cudaMemcpyAsync((char*)h->dev[i] + k * sb, h->cam[cams[k]][j], sb, cudaMemcpyDeviceToDevice, h->st);
        }
    }
    for (size_t i = 0; i < h->names.size(); i++) {
        if (h->isin[i]) { Dims d = h->dims[i]; d.d[0] = q; if (!h->ex->setInputShape(h->names[i].c_str(), d)) return 10; }
        h->ex->setTensorAddress(h->names[i].c_str(), h->dev[i]);
    }
    cudaEventRecord(h->e[1], h->st);
    if (!h->ex->enqueueV3(h->st)) return 3;
    cudaEventRecord(h->e[2], h->st);
    size_t pb = h->per[h->preds] * 4;
    cudaMemcpyAsync(h->hpred, h->dev[h->preds], pb * q, cudaMemcpyDeviceToHost, h->st);
    for (int k = 0; k < q; k++)
        for (size_t j = 0; j < h->states.size(); j++) {
            int o = h->states[j].second;
            size_t sb = h->per[o] * 4;
            cudaMemcpyAsync(h->cam[cams[k]][j], (char*)h->dev[o] + k * sb, sb, cudaMemcpyDeviceToDevice, h->st);
        }
    cudaEventRecord(h->e[3], h->st);
    if (cudaStreamSynchronize(h->st) != cudaSuccess) return 5;
    std::memcpy(out, h->hpred, pb * q);
    float a, b, c;
    cudaEventElapsedTime(&a, h->e[0], h->e[1]);
    cudaEventElapsedTime(&b, h->e[1], h->e[2]);
    cudaEventElapsedTime(&c, h->e[2], h->e[3]);
    tms[0] = a; tms[1] = b; tms[2] = c;
    tms[3] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

extern "C" int oe_trt_dump_x(void* p, int k, float* out) {
    auto* h = (H*)p;
    return cudaMemcpy(out, (float*)h->dev[h->x] + k * h->per[h->x], h->per[h->x] * 4, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : 1;
}

extern "C" void oe_trt_close(void* p) {
    auto* h = (H*)p;
    if (!h || h->closed) return;
    h->closed = true;
    if (h->st) cudaStreamSynchronize(h->st);
    for (auto* d : h->dvox) cudaFree(d);
    for (auto& c : h->cam) for (auto* d : c) cudaFree(d);
    for (auto* d : h->dev) cudaFree(d);
    if (h->hvox) cudaFreeHost(h->hvox);
    if (h->hpred) cudaFreeHost(h->hpred);
    for (int i = 0; i < 4; i++) if (h->e[i]) cudaEventDestroy(h->e[i]);
    if (h->st) cudaStreamDestroy(h->st);
    delete h->ex;
    delete h->eng;
    delete h->rt;
    delete h;
}
