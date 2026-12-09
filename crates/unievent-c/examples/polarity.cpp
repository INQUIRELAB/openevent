#include <cinttypes>
#include <cstdio>

#include "event_vision_sdk.hpp"

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s INPUT OUTPUT [FORMAT]\n", argv[0]);
        return 2;
    }
    try {
        auto reader = event_vision_sdk::reader::open(argv[1]);
        auto info = reader.info();
        auto stream = reader.open_stream();
        uint64_t on = 0, off = 0;
        ue_columns view;
        while (stream.next(view)) {
            for (size_t i = 0; i < view.len; i++) {
                if (view.p[i]) on++; else off++;
            }
        }
        auto ledger = stream.loss_ledger();
        auto summary = ledger.summary();
        std::printf("format=%s on=%" PRIu64 " off=%" PRIu64 " events=%" PRIu64 "\n", info.format, on, off, on + off);
        std::printf("ledger records=%" PRIu64 " clean=%d json=%s\n", summary.records, summary.clean, ledger.json().c_str());
        for (uint64_t i = 0; i < summary.records; i++) {
            auto r = ledger.record(static_cast<size_t>(i));
            std::printf("loss %s/%s events>=%" PRIu64 "\n", r.stage, r.cause, r.events_lo);
        }
        auto events = reader.read();
        auto columns = events.columns();
        auto geometry = events.geometry();
        uint64_t bytes = event_vision_sdk::write(columns, geometry.first, geometry.second, argv[2], argc > 3 ? argv[3] : nullptr);
        std::printf("wrote %zu events, %" PRIu64 " bytes, to %s\n", columns.len, bytes, argv[2]);
    } catch (const event_vision_sdk::error &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("open handles: %zu\n", ue_handles_open());
    return 0;
}
