#include <stdio.h>
#include <string.h>
#include "event_vision_sdk.h"

static int checks = 0;

#define EXPECT(call, want) do { \
    int32_t got_ = (call); \
    checks++; \
    if (got_ != (want)) { \
        fprintf(stderr, "line %d: %s returned %s, expected %s (%s)\n", __LINE__, #call, ue_status_name(got_), ue_status_name(want), ue_last_error()); \
        return 1; \
    } \
} while (0)

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    ue_reader reader, wrong;
    ue_stream stream, other;
    ue_events events;
    ue_ledger ledger;
    ue_columns view;
    ue_reader_info info;
    EXPECT(ue_open(NULL, NULL, &reader), UE_ERR_ARGUMENT);
    EXPECT(ue_open(argv[1], NULL, NULL), UE_ERR_ARGUMENT);
    EXPECT(ue_open("/nonexistent/event_vision_sdk/file.raw", NULL, &reader), UE_ERR_IO);
    if (strlen(ue_last_error()) == 0) return 3;
    EXPECT(ue_open(argv[1], NULL, &reader), UE_OK);
    EXPECT(ue_stream_open(reader, &stream), UE_OK);
    EXPECT(ue_stream_open(reader, &other), UE_OK);
    EXPECT(ue_read(reader, &events), UE_OK);
    EXPECT(ue_events_ledger(events, &ledger), UE_OK);
    EXPECT(ue_reader_close(reader), UE_OK);
    EXPECT(ue_reader_close(reader), UE_ERR_HANDLE);
    EXPECT(ue_reader_get_info(reader, &info), UE_ERR_HANDLE);
    EXPECT(ue_stream_open(reader, &stream), UE_ERR_HANDLE);
    EXPECT(ue_read(reader, &events), UE_ERR_HANDLE);
    EXPECT(ue_stream_next(stream, &view), UE_OK);
    wrong.id = other.id;
    EXPECT(ue_reader_close(wrong), UE_ERR_HANDLE);
    EXPECT(ue_stream_next(other, &view), UE_OK);
    EXPECT(ue_stream_close(stream), UE_OK);
    EXPECT(ue_stream_next(stream, &view), UE_ERR_HANDLE);
    EXPECT(ue_stream_close(stream), UE_ERR_HANDLE);
    EXPECT(ue_stream_close(other), UE_OK);
    EXPECT(ue_events_columns(events, &view), UE_OK);
    EXPECT(ue_events_free(events), UE_OK);
    EXPECT(ue_events_free(events), UE_ERR_HANDLE);
    EXPECT(ue_events_columns(events, &view), UE_ERR_HANDLE);
    EXPECT(ue_ledger_free(ledger), UE_OK);
    EXPECT(ue_ledger_free(ledger), UE_ERR_HANDLE);
    wrong.id = 0;
    EXPECT(ue_reader_close(wrong), UE_ERR_HANDLE);
    if (ue_handles_open() != 0) {
        fprintf(stderr, "%zu handles still open\n", ue_handles_open());
        return 1;
    }
    printf("misuse: %d checks returned the expected status\n", checks);
    return 0;
}
