#ifndef OES5_H
#define OES5_H
#include <stddef.h>
#include <stdint.h>

#ifndef OES5_BLOCK
#define OES5_BLOCK 65536
#endif
#define OES5_MAX_PACKET (20 * OES5_BLOCK + 65536)

typedef struct {
    uint16_t x, y;
    int16_t p;
    uint16_t pad;
    uint64_t t;
} oes5_event;

typedef struct {
    uint64_t blocks;
    uint64_t tok_mode[3];
    uint64_t dt_mode[4];
    uint64_t sp_mode[12];
    uint64_t pol_mode[6];
    uint64_t dt_bytes;
    uint64_t sp_bytes;
    uint64_t pol_bytes;
    uint64_t tok_bytes;
    uint64_t hdr_bytes;
} oes5_stats;

size_t oes5_bound(size_t n);
size_t oes5_encode_block(const oes5_event *in, unsigned n, uint32_t width, uint32_t height, uint8_t *out, oes5_stats *st, int level);
size_t oes5_encode(const oes5_event *in, size_t n, uint32_t width, uint32_t height, uint8_t *wire, oes5_stats *st, int level);
int oes5_check(const uint8_t *wire, size_t size, uint64_t *n, uint32_t *width, uint32_t *height, uint64_t *blocks);
uint64_t oes5_block_offset(const uint8_t *wire, uint64_t b);
uint64_t oes5_block_t0(const uint8_t *wire, uint64_t b);
int oes5_decode_block(const uint8_t *packet, size_t length, uint32_t width, uint32_t height, oes5_event *out, unsigned n);
int oes5_decode(const uint8_t *wire, size_t size, oes5_event *out, unsigned workers);
int oes5_decode_range(const uint8_t *wire, size_t size, uint64_t b0, uint64_t b1, oes5_event *out, unsigned workers);

#endif
