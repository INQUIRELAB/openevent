#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" int bd_post(const float* pr, int n, int pcols, float conf, float nms, float* out, int max_out) {
    std::vector<int> idx;
    std::vector<float> sc(n), cc(n);
    std::vector<int> cp(n);
    for (int i = 0; i < n; i++) {
        const float* r = pr + (size_t)i * pcols;
        int best = 0; float bv = r[5];
        for (int c = 1; c < pcols - 5; c++) if (r[5 + c] > bv) { bv = r[5 + c]; best = c; }
        cc[i] = bv; cp[i] = best; sc[i] = r[4] * bv;
        if (sc[i] >= conf) idx.push_back(i);
    }
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    std::vector<float> bx(idx.size() * 4), ar(idx.size());
    for (size_t j = 0; j < idx.size(); j++) {
        const float* r = pr + (size_t)idx[j] * pcols;
        bx[4 * j] = r[0] - 0.5f * r[2]; bx[4 * j + 1] = r[1] - 0.5f * r[3];
        bx[4 * j + 2] = r[0] + 0.5f * r[2]; bx[4 * j + 3] = r[1] + 0.5f * r[3];
        ar[j] = (bx[4 * j + 2] - bx[4 * j]) * (bx[4 * j + 3] - bx[4 * j + 1]);
    }
    std::vector<char> dead(idx.size(), 0);
    int k = 0;
    for (size_t j = 0; j < idx.size(); j++) {
        if (dead[j]) continue;
        if (k < max_out) {
            const float* r = pr + (size_t)idx[j] * pcols;
            float* o = out + (size_t)k * 7;
            o[0] = bx[4 * j]; o[1] = bx[4 * j + 1]; o[2] = bx[4 * j + 2]; o[3] = bx[4 * j + 3];
            o[4] = r[4]; o[5] = cc[idx[j]]; o[6] = (float)cp[idx[j]];
            k++;
        }
        for (size_t m = j + 1; m < idx.size(); m++) {
            if (dead[m] || cp[idx[m]] != cp[idx[j]]) continue;
            float xx1 = std::max(bx[4 * j], bx[4 * m]), yy1 = std::max(bx[4 * j + 1], bx[4 * m + 1]);
            float xx2 = std::min(bx[4 * j + 2], bx[4 * m + 2]), yy2 = std::min(bx[4 * j + 3], bx[4 * m + 3]);
            float inter = std::max(xx2 - xx1, 0.f) * std::max(yy2 - yy1, 0.f);
            float iou = inter / std::max(ar[j] + ar[m] - inter, 1e-12f);
            if (iou > nms) dead[m] = 1;
        }
    }
    return k;
}

extern "C" void bd_kin(const float* lb, int nl, const float* pb, int npv, int last_w, int prev_w, double* res, uint8_t* mask) {
    for (int i = 0; i < 64; i++) mask[i] = 1;
    res[0] = 0.0; res[1] = 0.0; res[2] = 0.0;
    if (nl <= 0) return;
    std::vector<int> hi;
    for (int i = 0; i < nl; i++) if (lb[i * 7 + 4] * lb[i * 7 + 5] >= 0.25f) hi.push_back(i);
    if (hi.empty()) return;
    const float sx = (float)(8.0 / 640.0), sy = (float)(8.0 / 360.0);
    for (int h : hi) {
        const float* r = lb + h * 7;
        int xs0 = std::min(7, std::max(0, (int)(r[0] * sx))), xs1 = std::min(7, std::max(0, (int)(r[2] * sx)));
        int ys0 = std::min(7, std::max(0, (int)(r[1] * sy))), ys1 = std::min(7, std::max(0, (int)(r[3] * sy)));
        for (int y = ys0; y <= ys1; y++) for (int x = xs0; x <= xs1; x++) mask[y * 8 + x] = 0;
    }
    double omega = 0.04, gamma = 0.0;
    if (npv > 0 && prev_w >= 0 && last_w > prev_w) {
        std::vector<int> pv;
        for (int i = 0; i < npv; i++) if (pb[i * 7 + 4] * pb[i * 7 + 5] >= 0.20f) pv.push_back(i);
        if (!pv.empty()) {
            float dt = (float)(last_w - prev_w);
            bool any = false; float mnv = 0.f, mgv = 0.f;
            for (int h : hi) {
                const float* r = lb + h * 7;
                float cx = 0.5f * (r[0] + r[2]), cy = 0.5f * (r[1] + r[3]);
                float cw = std::max(10.f, r[2] - r[0]), ch = std::max(10.f, r[3] - r[1]);
                int bj = -1; float bd = 0.f;
                for (int j : pv) {
                    const float* q = pb + j * 7;
                    float px = 0.5f * (q[0] + q[2]), py = 0.5f * (q[1] + q[3]);
                    float dx = cx - px, dy = cy - py;
                    float d2 = dx * dx + dy * dy;
                    if (bj < 0 || d2 < bd) { bd = d2; bj = j; }
                }
                float dist = std::sqrt(bd), diag = std::sqrt(cw * cw + ch * ch);
                if (dist < 2.2f * diag) {
                    const float* q = pb + bj * 7;
                    float pw = std::max(10.f, q[2] - q[0]);
                    float nv = (dist / std::min(cw, ch)) / dt;
                    float gv = std::fabs(cw - pw) / (cw * dt);
                    if (!any || nv > mnv) mnv = nv;
                    if (!any || gv > mgv) mgv = gv;
                    any = true;
                }
            }
            if (any) {
                omega = std::min(2.0, std::max(omega, (double)mnv));
                gamma = std::min(1.0, (double)mgv);
            }
        }
    }
    res[0] = omega; res[1] = gamma; res[2] = (double)hi.size();
}
