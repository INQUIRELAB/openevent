#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
#else
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define ESCAPE(p) __asm__ volatile("" : : "r"(p) : "memory")
#else
#define ESCAPE(p) _ReadWriteBarrier()
#endif

enum { HEAP_SEAL, MAP_SEAL, COPY, FRESH_COPY, SIDES };
static const char *NAMES[SIDES] = {"heap_seal_pair", "map_seal_pair", "memcpy", "malloc_memcpy_free"};

static size_t page_size(void) {
#ifdef _WIN32
    SYSTEM_INFO s;
    GetSystemInfo(&s);
    return s.dwPageSize;
#else
    return (size_t)sysconf(_SC_PAGESIZE);
#endif
}

static double now_us(void) {
#ifdef _WIN32
    static LARGE_INTEGER f;
    LARGE_INTEGER t;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e6 / (double)f.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
#endif
}

static void *aligned(size_t page, size_t span) {
#ifdef _WIN32
    return _aligned_malloc(span, page);
#else
    void *p = 0;
    return posix_memalign(&p, page, span) ? 0 : p;
#endif
}

static void *own_map(size_t span) {
#ifdef _WIN32
    return VirtualAlloc(0, span, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void *p = mmap(0, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? 0 : p;
#endif
}

static int protect(char *p, size_t span, int writable) {
#ifdef _WIN32
    DWORD old;
    return !VirtualProtect(p, span, writable ? PAGE_READWRITE : PAGE_READONLY, &old);
#else
    return mprotect(p, span, writable ? PROT_READ | PROT_WRITE : PROT_READ);
#endif
}

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(const double *v, int n) {
    double *s = malloc(n * sizeof *s);
    memcpy(s, v, n * sizeof *s);
    qsort(s, n, sizeof *s, cmp);
    double m = n % 2 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
    free(s);
    return m;
}

typedef struct {
    char *heap, *map, *src, *dst;
    size_t bytes, span;
} Bufs;

static void condition(const Bufs *b) {
    memset(b->heap, 1, b->span);
    memset(b->map, 1, b->span);
    memset(b->src, 1, b->span);
    memset(b->dst, 1, b->span);
    ESCAPE(b->heap);
    ESCAPE(b->map);
    ESCAPE(b->src);
    ESCAPE(b->dst);
}

static double run(int side, const Bufs *b, int iters) {
    double t0 = now_us();
    for (int i = 0; i < iters; i++) {
        switch (side) {
        case HEAP_SEAL:
        case MAP_SEAL: {
            char *p = side == HEAP_SEAL ? b->heap : b->map;
            if (protect(p, b->span, 0) || protect(p, b->span, 1)) {
                perror("protect");
                exit(1);
            }
            break;
        }
        case COPY:
            memcpy(b->dst, b->src, b->bytes);
            ESCAPE(b->dst);
            break;
        default: {
            char *d = malloc(b->bytes);
            memcpy(d, b->src, b->bytes);
            ESCAPE(d);
            free(d);
        }
        }
    }
    return (now_us() - t0) / iters;
}

int main(int argc, char **argv) {
    size_t bytes = argc > 1 ? strtoull(argv[1], 0, 10) : 440000;
    int rounds = argc > 2 ? atoi(argv[2]) : 16, iters = argc > 3 ? atoi(argv[3]) : 2000;
    size_t page = page_size(), span = (bytes + page - 1) / page * page;
    Bufs b = {aligned(page, span), own_map(span), aligned(page, span), aligned(page, span), bytes, span};
    if (!b.heap || !b.map || !b.src || !b.dst) {
        perror("alloc");
        return 1;
    }
    double *v[SIDES];
    for (int s = 0; s < SIDES; s++) v[s] = malloc(rounds * sizeof(double));
    condition(&b);
    for (int s = 0; s < SIDES; s++) run(s, &b, iters);
    printf("# bytes=%zu span=%zu page=%zu rounds=%d iters=%d\n", bytes, span, page, rounds, iters);
    printf("# conditioning limits: malloc_memcpy_free allocates its destination inside the timing; every buffer is rewritten once per block of iters, not per iteration; the side order rotates positions, not every predecessor pair\n");
    printf("round\tposition\tside\tus\n");
    for (int r = 0; r < rounds; r++) {
        for (int k = 0; k < SIDES; k++) {
            int s = (r + k) % SIDES;
            if (r / SIDES % 2) s = SIDES - 1 - s;
            condition(&b);
            v[s][r] = run(s, &b, iters);
            printf("%d\t%d\t%s\t%.3f\n", r, k, NAMES[s], v[s][r]);
        }
    }
    for (int s = 0; s < SIDES; s++) {
        double lo = v[s][0], hi = v[s][0];
        for (int r = 1; r < rounds; r++) {
            lo = v[s][r] < lo ? v[s][r] : lo;
            hi = v[s][r] > hi ? v[s][r] : hi;
        }
        printf("# %s median=%.3f min=%.3f max=%.3f\n", NAMES[s], median(v[s], rounds), lo, hi);
    }
    return 0;
}
