#define _DEFAULT_SOURCE
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "event_vision_sdk.h"

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    printf("header ABI %d, library ABI %u\n", UE_ABI_VERSION, ue_abi_version());
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    char *m = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED || mprotect(m + page, page, PROT_NONE) != 0) return 3;
    ue_open_options *o = (ue_open_options *)(m + page - sizeof *o);
    memset(o, 0, sizeof *o);
    o->time_base = UE_TIME_FIRST;
    o->format = argc > 2 ? argv[2] : NULL;
    ue_reader r;
    int s = ue_open(argv[1], o, &r);
    printf("ue_open %d\n", s);
    if (s == UE_OK) ue_reader_close(r);
    return 0;
}
