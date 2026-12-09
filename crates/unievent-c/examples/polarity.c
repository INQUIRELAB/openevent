#include <inttypes.h>
#include <stdio.h>
#include "event_vision_sdk.h"

static int fail(const char *what, int32_t status) {
    fprintf(stderr, "%s: %s: %s\n", what, ue_status_name(status), ue_last_error());
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s INPUT OUTPUT [FORMAT]\n", argv[0]);
        return 2;
    }
    ue_reader reader;
    ue_stream stream;
    ue_events events;
    ue_ledger ledger;
    ue_columns view;
    ue_reader_info info;
    int32_t st = ue_open(argv[1], NULL, &reader);
    if (st != UE_OK) return fail("open", st);
    if ((st = ue_reader_get_info(reader, &info)) != UE_OK) return fail("info", st);
    if ((st = ue_stream_open(reader, &stream)) != UE_OK) return fail("stream", st);
    uint64_t on = 0, off = 0;
    while ((st = ue_stream_next(stream, &view)) == UE_OK) {
        for (size_t i = 0; i < view.len; i++) {
            if (view.p[i]) on++; else off++;
        }
    }
    if (st != UE_END) return fail("next", st);
    if ((st = ue_stream_ledger(stream, &ledger)) != UE_OK) return fail("ledger", st);
    const char *json;
    ue_ledger_summary summary;
    ue_ledger_json(ledger, &json, NULL);
    ue_ledger_get_summary(ledger, &summary);
    printf("format=%s on=%" PRIu64 " off=%" PRIu64 " events=%" PRIu64 "\n", info.format, on, off, on + off);
    printf("ledger records=%" PRIu64 " clean=%d json=%s\n", summary.records, summary.clean, json);
    for (uint64_t i = 0; i < summary.records; i++) {
        ue_loss_record r;
        ue_ledger_record(ledger, (size_t)i, &r);
        printf("loss %s/%s events>=%" PRIu64 "\n", r.stage, r.cause, r.events_lo);
    }
    ue_ledger_free(ledger);
    ue_stream_close(stream);
    if ((st = ue_read(reader, &events)) != UE_OK) return fail("read", st);
    uint16_t width, height;
    uint64_t bytes = 0;
    ue_events_columns(events, &view);
    ue_events_geometry(events, &width, &height);
    st = ue_write(&view, width, height, argv[2], argc > 3 ? argv[3] : NULL, NULL, &bytes);
    if (st != UE_OK) return fail("write", st);
    printf("wrote %zu events, %" PRIu64 " bytes, to %s\n", view.len, bytes, argv[2]);
    ue_events_free(events);
    ue_reader_close(reader);
    printf("open handles: %zu\n", ue_handles_open());
    return 0;
}
