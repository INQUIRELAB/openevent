#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define W 640
#define HP 384
#define HV 360
#define NB 10
#define NV (2 * NB * HP * W)

static double mono_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }

static int64_t *E; static int nw, wi, done;
static int64_t wstart, wend;
static uint8_t *cnt; static uint32_t *touched; static int64_t ntouch;
static int64_t nev, tile[64];
static FILE *fv, *fo, *fm; static uint64_t voff;
static double t_last;
static int scan;
static int64_t s_first = -1, s_last, s_n;

static void setwin(void) { wend = E[wi] + 1; wstart = wend - 50000; }

static uint32_t *kix; static int64_t *kt; static int64_t nk, kcap, tmin, tmax;

static void flush(void) {
    static uint32_t buf[1 << 16]; int nb = 0;
    int64_t span = tmax - tmin; if (span < 1) span = 1;
    for (int64_t i = 0; i < nk; i++) {
        int64_t tb = ((kt[i] - tmin) * NB) / span; if (tb < 0) tb = 0; if (tb >= NB) tb = NB - 1;
        uint32_t sp = kix[i]; uint32_t p = sp >> 23, yx = sp & 0x7FFFFF;
        uint32_t ix = (uint32_t)(((int64_t)p * NB + tb) * HP * W) + yx;
        if (cnt[ix] == 0) touched[ntouch++] = ix;
        if (cnt[ix] < 255) cnt[ix]++;
    }
    nk = 0; tmin = INT64_MAX; tmax = INT64_MIN;
    for (int64_t i = 0; i < ntouch; i++) {
        uint32_t ix = touched[i]; uint32_t v = cnt[ix] < 10 ? cnt[ix] : 10;
        buf[nb++] = ix | (v << 24); cnt[ix] = 0;
        if (nb == (1 << 16)) { fwrite(buf, 4, nb, fv); nb = 0; }
    }
    if (nb) fwrite(buf, 4, nb, fv);
    voff += (uint64_t)ntouch;
    fwrite(&voff, 8, 1, fo);
    double t = mono_ns();
    int64_t row[67]; row[0] = nev; row[1] = ntouch; row[2] = (int64_t)(t - t_last);
    memcpy(row + 3, tile, sizeof(tile));
    fwrite(row, 8, 67, fm);
    t_last = t; ntouch = 0; nev = 0; memset(tile, 0, sizeof(tile));
}

static inline void emit(int x, int y, int p, int64_t t) {
    if (scan) { if (s_first < 0) s_first = t; s_last = t; s_n++; return; }
    if (done) return;
    while (t >= wend) { flush(); wi++; if (wi >= nw) { done = 1; return; } setwin(); }
    if (t < wstart || x >= 1280 || y >= 720 || x < 0 || y < 0) return;
    nev++; tile[(y / 90) * 8 + (x / 160)]++;
    if (t < tmin) tmin = t;
    if (t > tmax) tmax = t;
    if ((x & 1) && (y & 1)) {
        int xs = x >> 1, ys = y >> 1;
        if (nk == kcap) { kcap *= 2; kix = realloc(kix, kcap * 4); kt = realloc(kt, kcap * 8); }
        kix[nk] = ((uint32_t)p << 23) | (uint32_t)(ys * W + xs); kt[nk] = t; nk++;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: evt3_prep RAW ENDS OUTPREFIX | evt3_prep RAW --scan\n"); return 2; }
    FILE *f = fopen(argv[1], "rb"); if (!f) { perror("raw"); return 1; }
    scan = strcmp(argv[2], "--scan") == 0;
    if (!scan) {
        FILE *fe = fopen(argv[2], "r"); if (!fe) { perror("ends"); return 1; }
        int cap = 1024; E = malloc(cap * 8); nw = 0; long long v;
        while (fscanf(fe, "%lld", &v) == 1) { if (nw == cap) { cap *= 2; E = realloc(E, cap * 8); } E[nw++] = v; }
        fclose(fe);
        char p[4096];
        snprintf(p, sizeof p, "%s.vox", argv[3]); fv = fopen(p, "wb");
        snprintf(p, sizeof p, "%s.off", argv[3]); fo = fopen(p, "wb");
        snprintf(p, sizeof p, "%s.meta", argv[3]); fm = fopen(p, "wb");
        if (!fv || !fo || !fm) { perror("out"); return 1; }
        cnt = calloc(NV, 1); touched = malloc((size_t)NV * 4);
        kcap = 1 << 20; kix = malloc(kcap * 4); kt = malloc(kcap * 8); nk = 0; tmin = INT64_MAX; tmax = INT64_MIN;
        wi = 0; setwin(); voff = 0; fwrite(&voff, 8, 1, fo);
    }
    char line[4096]; long pos = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] != '%') break;
        pos = ftell(f);
        if (strncmp(line, "% end", 5) == 0) break;
    }
    fseek(f, pos, SEEK_SET);
    size_t CH = 1 << 24; uint16_t *b = malloc(CH * 2);
    int y = 0, bx = 0, pol = 0, seen = 0; int64_t hi = 0, lo = 0, wrap = 0, last_hi = -1;
    t_last = mono_ns();
    size_t n;
    while ((n = fread(b, 2, CH, f)) > 0 && !done) {
        for (size_t i = 0; i < n; i++) {
            uint16_t w = b[i]; int ty = w >> 12;
            switch (ty) {
            case 0x8: { int64_t h = w & 0xFFF; if (last_hi >= 0 && h < last_hi && (last_hi - h) > 2048) wrap += (int64_t)1 << 24; last_hi = h; hi = h; seen = 1; break; }
            case 0x6: lo = w & 0xFFF; break;
            case 0x0: y = w & 0x7FF; break;
            case 0x2: if (seen) emit(w & 0x7FF, y, (w >> 11) & 1, wrap + ((hi << 12) | lo)); break;
            case 0x3: bx = w & 0x7FF; pol = (w >> 11) & 1; break;
            case 0x4: { if (seen) { int64_t t = wrap + ((hi << 12) | lo); for (int k = 0; k < 12; k++) if (w & (1 << k)) emit(bx + k, y, pol, t); } bx += 12; break; }
            case 0x5: { if (seen) { int64_t t = wrap + ((hi << 12) | lo); for (int k = 0; k < 8; k++) if (w & (1 << k)) emit(bx + k, y, pol, t); } bx += 8; break; }
            default: break;
            }
            if (done) break;
        }
    }
    if (scan) { printf("{\"first_us\": %lld, \"last_us\": %lld, \"events\": %lld}\n", (long long)s_first, (long long)s_last, (long long)s_n); return 0; }
    while (!done) { flush(); wi++; if (wi >= nw) done = 1; else setwin(); }
    fclose(fv); fclose(fo); fclose(fm);
    printf("windows %d vox %llu\n", nw, (unsigned long long)voff);
    return 0;
}
