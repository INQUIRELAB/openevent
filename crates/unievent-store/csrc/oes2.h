#ifndef OES2_H
#define OES2_H
#include <stddef.h>
#include <stdint.h>

#ifndef OES2_BLOCK
#define OES2_BLOCK 65536
#endif
#define OES2_MAX_PACKET (16 * OES2_BLOCK + 64)

typedef struct {
    uint16_t x, y;
    int16_t p;
    uint16_t pad;
    uint64_t t;
} oes2_event;

typedef struct {
    uint64_t field[4], book, overhead, literals, pctx_events;
} oes2_ledger;

size_t oes2_bound(size_t n);
size_t oes2_encode(const oes2_event *in, size_t n, uint32_t width, uint32_t height, uint8_t *wire, oes2_ledger *ledger, int level);
size_t oes2_encode_block(const oes2_event *in, unsigned n, uint8_t *out, oes2_ledger *ledger, int level);
int oes2_check(const uint8_t *wire, size_t size, uint64_t *n, uint32_t *width, uint32_t *height, uint64_t *blocks);
uint64_t oes2_block_offset(const uint8_t *wire, uint64_t b);
uint64_t oes2_block_t0(const uint8_t *wire, uint64_t b);
int oes2_decode_block(const uint8_t *packet, size_t length, oes2_event *out, unsigned n);
int oes2_decode(const uint8_t *wire, size_t size, oes2_event *out, unsigned workers);
int oes2_decode_range(const uint8_t *wire, size_t size, uint64_t b0, uint64_t b1, oes2_event *out, unsigned workers);

#endif
