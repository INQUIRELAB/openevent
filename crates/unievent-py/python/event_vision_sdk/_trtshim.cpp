#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace nvinfer1;

namespace {
struct Log : ILogger {
    void log(Severity s, const char* m) noexcept override {
        if (s <= Severity::kERROR) std::fprintf(stderr, "tensorrt: %s\n", m);
    }
};

struct Ctx {
    Log log;
    IRuntime* rt = nullptr;
    ICudaEngine* eng = nullptr;
    IExecutionContext* ex = nullptr;
    cudaStream_t st = nullptr;
    std::vector<std::string> names;
    std::vector<void*> dev;
    std::vector<size_t> bytes;
    int x = -1;
    int preds = -1;
    std::vector<std::pair<int, int>> states;
    std::vector<float*> host_x;
    std::vector<void*> mapped_x;
    bool mapped = false;
    bool device = false;
    float* host_preds = nullptr;
};

void fail(char* err, int n, const std::string& m) {
    std::snprintf(err, n, "%s", m.c_str());
}
}

extern "C" void* trt_open(const char* path, int nbuf, char* err, int errlen) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fail(err, errlen, std::string("cannot read ") + path); return nullptr; }
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto* c = new Ctx();
    c->rt = createInferRuntime(c->log);
    c->eng = c->rt ? c->rt->deserializeCudaEngine(blob.data(), blob.size()) : nullptr;
    c->ex = c->eng ? c->eng->createExecutionContext() : nullptr;
    if (!c->ex) { fail(err, errlen, "the engine did not load"); return nullptr; }
    if (cudaStreamCreate(&c->st) != cudaSuccess) { fail(err, errlen, "cudaStreamCreate failed"); return nullptr; }
    int n = c->eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char* name = c->eng->getIOTensorName(i);
        Dims d = c->eng->getTensorShape(name);
        size_t elems = 1;
        for (int k = 0; k < d.nbDims; k++) elems *= (size_t)d.d[k];
        if (c->eng->getTensorDataType(name) != DataType::kFLOAT) { fail(err, errlen, std::string("tensor ") + name + " is not float32"); return nullptr; }
        void* p = nullptr;
        if (cudaMalloc(&p, elems * 4) != cudaSuccess || cudaMemset(p, 0, elems * 4) != cudaSuccess) { fail(err, errlen, "cudaMalloc failed"); return nullptr; }
        c->names.push_back(name);
        c->dev.push_back(p);
        c->bytes.push_back(elems * 4);
        if (std::strcmp(name, "x") == 0) c->x = i;
        if (std::strcmp(name, "preds") == 0) c->preds = i;
    }
    for (int i = 0; i < n; i++) {
        if (c->eng->getTensorIOMode(c->names[i].c_str()) != TensorIOMode::kINPUT || i == c->x) continue;
        std::string out = c->names[i] + "_out";
        for (int j = 0; j < n; j++) if (c->names[j] == out) c->states.push_back({i, j});
    }
    if (c->x < 0 || c->preds < 0) { fail(err, errlen, "the engine has no x input or preds output"); return nullptr; }
    const char* m = std::getenv("TRTSHIM_MAPPED");
    const char* dv = std::getenv("TRTSHIM_DEVICE");
    c->device = dv && dv[0] == '1';
    c->mapped = !c->device && m && m[0] == '1';
    for (int b = 0; b < nbuf; b++) {
        void* h = nullptr;
        if (cudaHostAlloc(&h, c->bytes[c->x], c->mapped ? cudaHostAllocMapped : cudaHostAllocDefault) != cudaSuccess) { fail(err, errlen, "cudaHostAlloc failed"); return nullptr; }
        std::memset(h, 0, c->bytes[c->x]);
        c->host_x.push_back((float*)h);
        void* d = nullptr;
        if (c->mapped && cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) { fail(err, errlen, "cudaHostGetDevicePointer failed"); return nullptr; }
        if (c->device && (cudaMalloc(&d, c->bytes[c->x]) != cudaSuccess || cudaMemset(d, 0, c->bytes[c->x]) != cudaSuccess)) { fail(err, errlen, "cudaMalloc input failed"); return nullptr; }
        c->mapped_x.push_back(d);
    }
    void* hp = nullptr;
    if (cudaMallocHost(&hp, c->bytes[c->preds]) != cudaSuccess) { fail(err, errlen, "cudaMallocHost failed"); return nullptr; }
    c->host_preds = (float*)hp;
    return c;
}

extern "C" float* trt_input(void* p, int b) { return ((Ctx*)p)->host_x[b]; }
extern "C" void* trt_input_dev(void* p, int b) { auto* c = (Ctx*)p; return c->device ? c->mapped_x[b] : nullptr; }
extern "C" size_t trt_input_floats(void* p) { auto* c = (Ctx*)p; return c->bytes[c->x] / 4; }
extern "C" size_t trt_preds_floats(void* p) { auto* c = (Ctx*)p; return c->bytes[c->preds] / 4; }
extern "C" const float* trt_preds(void* p) { return ((Ctx*)p)->host_preds; }

extern "C" int trt_upload(void* p, int b) {
    auto* c = (Ctx*)p;
    if (c->mapped || c->device) { c->dev[c->x] = c->mapped_x[b]; return 0; }
    if (cudaMemcpyAsync(c->dev[c->x], c->host_x[b], c->bytes[c->x], cudaMemcpyHostToDevice, c->st) != cudaSuccess) return 1;
    return cudaStreamSynchronize(c->st) == cudaSuccess ? 0 : 2;
}

extern "C" int trt_run(void* p) {
    auto* c = (Ctx*)p;
    for (size_t i = 0; i < c->names.size(); i++) c->ex->setTensorAddress(c->names[i].c_str(), c->dev[i]);
    if (!c->ex->enqueueV3(c->st)) return 3;
    if (cudaMemcpyAsync(c->host_preds, c->dev[c->preds], c->bytes[c->preds], cudaMemcpyDeviceToHost, c->st) != cudaSuccess) return 4;
    if (cudaStreamSynchronize(c->st) != cudaSuccess) return 5;
    for (auto& s : c->states) std::swap(c->dev[s.first], c->dev[s.second]);
    return 0;
}

extern "C" int trt_reset(void* p) {
    auto* c = (Ctx*)p;
    for (auto& s : c->states) {
        if (cudaMemset(c->dev[s.first], 0, c->bytes[s.first]) != cudaSuccess) return 1;
        if (cudaMemset(c->dev[s.second], 0, c->bytes[s.second]) != cudaSuccess) return 2;
    }
    return 0;
}

extern "C" int trt_nms_out(const float* p, size_t rows, int cols, float conf, float iou, float* out, int cap) {
    struct D { float x1, y1, x2, y2, s, obj, cs; int c; };
    static thread_local std::vector<D> d;
    static thread_local std::vector<char> gone;
    d.clear();
    for (size_t i = 0; i < rows; i++) {
        const float* r = p + i * size_t(cols);
        int k = 0;
        for (int j = 1; j < cols - 5; j++) if (r[5 + j] > r[5 + k]) k = j;
        float s = r[4] * r[5 + k];
        if (s >= conf) d.push_back({r[0] - r[2] / 2, r[1] - r[3] / 2, r[0] + r[2] / 2, r[1] + r[3] / 2, s, r[4], r[5 + k], k});
    }
    std::sort(d.begin(), d.end(), [](const D& a, const D& b) { return a.s > b.s; });
    gone.assign(d.size(), 0);
    int kept = 0;
    for (size_t i = 0; i < d.size(); i++) {
        if (gone[i]) continue;
        const D& a = d[i];
        if (out && kept < cap) {
            float* o = out + 7 * size_t(kept);
            o[0] = a.x1; o[1] = a.y1; o[2] = a.x2; o[3] = a.y2; o[4] = a.obj; o[5] = a.cs; o[6] = float(a.c);
        }
        kept++;
        float aa = (a.x2 - a.x1) * (a.y2 - a.y1);
        for (size_t j = i + 1; j < d.size(); j++) {
            const D& b = d[j];
            if (gone[j] || b.c != a.c) continue;
            float w = std::min(a.x2, b.x2) - std::max(a.x1, b.x1), h = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
            if (w <= 0 || h <= 0) continue;
            float in = w * h;
            if (in / (aa + (b.x2 - b.x1) * (b.y2 - b.y1) - in) > iou) gone[j] = 1;
        }
    }
    return kept;
}

extern "C" int trt_nms(const float* p, size_t rows, int cols, float conf, float iou) {
    return trt_nms_out(p, rows, cols, conf, iou, nullptr, 0);
}
