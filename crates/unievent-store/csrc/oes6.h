#ifndef OES6_H
#define OES6_H
#include <stddef.h>
#include <stdint.h>

#ifndef OES6_BLOCK
#define OES6_BLOCK 262144
#endif
#define OES6_MAX_PACKET (20 * OES6_BLOCK + 65536)

typedef struct {
    uint16_t x, y;
    int16_t p;
    uint16_t pad;
    uint64_t t;
} oes6_event;

typedef struct {
    uint64_t blocks;
    uint64_t tok_mode[3];
    uint64_t dt_mode[6];
    uint64_t sp_mode[14];
    uint64_t pol_mode[8];
    uint64_t dt_bytes;
    uint64_t sp_bytes;
    uint64_t pol_bytes;
    uint64_t tok_bytes;
    uint64_t hdr_bytes;
} oes6_stats;

size_t oes6_bound(size_t n);
size_t oes6_encode_block(const oes6_event *in, unsigned n, uint32_t width, uint32_t height, uint8_t *out, oes6_stats *st, int level);
size_t oes6_encode(const oes6_event *in, size_t n, uint32_t width, uint32_t height, uint8_t *wire, oes6_stats *st, int level);
int oes6_check(const uint8_t *wire, size_t size, uint64_t *n, uint32_t *width, uint32_t *height, uint64_t *blocks);
uint64_t oes6_block_offset(const uint8_t *wire, uint64_t b);
uint64_t oes6_block_t0(const uint8_t *wire, uint64_t b);
int oes6_decode_block(const uint8_t *packet, size_t length, uint32_t width, uint32_t height, oes6_event *out, unsigned n);
int oes6_decode(const uint8_t *wire, size_t size, oes6_event *out, unsigned workers);
int oes6_decode_range(const uint8_t *wire, size_t size, uint64_t b0, uint64_t b1, oes6_event *out, unsigned workers);

#endif
