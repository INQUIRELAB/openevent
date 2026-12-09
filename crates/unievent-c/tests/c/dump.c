#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "event_vision_sdk.h"

static int put(const void *p, size_t n) { return n == 0 || fwrite(p, 1, n, stdout) == n; }

static int frame(char tag, const ue_columns *c) {
    uint64_t n = c->len;
    return put(&tag, 1) && put(&n, 8) && put(c->t, n * 8) && put(c->x, n * 2) && put(c->y, n * 2) && put(c->p, n);
}

static int ledger_frame(char tag, ue_ledger l) {
    const char *json;
    size_t len;
    if (ue_ledger_json(l, &json, &len) != UE_OK) return 0;
    uint64_t n = len;
    return put(&tag, 1) && put(&n, 8) && put(json, len);
}

static int32_t record_frame(const ue_event *ev, size_t n, void *ctx) {
    char tag = 'R';
    uint64_t len = n;
    if (!(put(&tag, 1) && put(&len, 8) && put(ev, n * sizeof *ev))) *(int *)ctx = 1;
    return 0;
}

static int fail(const char *what, int32_t st) {
    fprintf(stderr, "%s: %s: %s\n", what, ue_status_name(st), ue_last_error());
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    ue_reader reader;
    ue_stream stream;
    ue_events events;
    ue_ledger ledger;
    ue_columns view;
    int32_t st;
    if ((st = ue_open(argv[1], NULL, &reader)) != UE_OK) return fail("open", st);
    if ((st = ue_stream_open(reader, &stream)) == UE_ERR_UNSUPPORTED) {
        uint64_t zero = 0;
        if (!(put("U", 1) && put(&zero, 8))) return 4;
    } else {
        if (st != UE_OK) return fail("stream", st);
        while ((st = ue_stream_next(stream, &view)) == UE_OK)
            if (!frame('C', &view)) return 4;
        if (st != UE_END) return fail("next", st);
        if ((st = ue_stream_ledger(stream, &ledger)) != UE_OK) return fail("stream ledger", st);
        if (!ledger_frame('L', ledger)) return 4;
        ue_ledger_free(ledger);
        ue_stream_close(stream);
    }
    if ((st = ue_read(reader, &events)) != UE_OK) return fail("read", st);
    ue_events_columns(events, &view);
    if (!frame('W', &view)) return 4;
    if ((st = ue_events_ledger(events, &ledger)) != UE_OK) return fail("events ledger", st);
    if (!ledger_frame('M', ledger)) return 4;
    ue_ledger_free(ledger);
    ue_events_free(events);
    int broken = 0;
    if ((st = ue_stream_records(reader, record_frame, &broken, &ledger)) != UE_OK) return fail("records", st);
    if (broken || !ledger_frame('N', ledger)) return 4;
    ue_ledger_free(ledger);
    ue_reader_close(reader);
    return fflush(stdout) == 0 ? 0 : 4;
}
