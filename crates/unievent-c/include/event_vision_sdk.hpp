#ifndef EVENT_VISION_SDK_HPP
#define EVENT_VISION_SDK_HPP

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "event_vision_sdk.h"

namespace event_vision_sdk {

class error : public std::runtime_error {
public:
    error(int32_t code, const std::string &what) : std::runtime_error(what), code_(code) {}
    int32_t code() const noexcept { return code_; }

private:
    int32_t code_;
};

inline int32_t check(int32_t status) {
    if (status < 0) throw error(status, std::string(ue_status_name(status)) + ": " + ue_last_error());
    return status;
}

template <typename H, int32_t (*Close)(H)>
class handle {
public:
    handle() noexcept : h_{0} {}
    explicit handle(H h) noexcept : h_(h) {}
    handle(const handle &) = delete;
    handle &operator=(const handle &) = delete;
    handle(handle &&o) noexcept : h_(o.h_) { o.h_.id = 0; }
    handle &operator=(handle &&o) noexcept {
        if (this != &o) {
            reset();
            h_ = o.h_;
            o.h_.id = 0;
        }
        return *this;
    }
    ~handle() { reset(); }
    void reset() noexcept {
        if (h_.id != 0) {
            Close(h_);
            h_.id = 0;
        }
    }
    H get() const noexcept { return h_; }
    explicit operator bool() const noexcept { return h_.id != 0; }

protected:
    H h_;
};

class ledger : public handle<ue_ledger, ue_ledger_free> {
public:
    using handle::handle;
    ue_ledger_summary summary() const {
        ue_ledger_summary s;
        check(ue_ledger_get_summary(h_, &s));
        return s;
    }
    std::string json() const {
        const char *j = nullptr;
        size_t n = 0;
        check(ue_ledger_json(h_, &j, &n));
        return std::string(j, n);
    }
    ue_loss_record record(size_t i) const {
        ue_loss_record r;
        check(ue_ledger_record(h_, i, &r));
        return r;
    }
};

class events : public handle<ue_events, ue_events_free> {
public:
    using handle::handle;
    ue_columns columns() const {
        ue_columns c;
        check(ue_events_columns(h_, &c));
        return c;
    }
    std::pair<uint16_t, uint16_t> geometry() const {
        uint16_t w = 0, h = 0;
        check(ue_events_geometry(h_, &w, &h));
        return {w, h};
    }
    event_vision_sdk::ledger loss_ledger() const {
        ue_ledger l;
        check(ue_events_ledger(h_, &l));
        return event_vision_sdk::ledger(l);
    }
};

class stream : public handle<ue_stream, ue_stream_close> {
public:
    using handle::handle;
    bool next(ue_columns &view) { return check(ue_stream_next(h_, &view)) == UE_OK; }
    event_vision_sdk::ledger loss_ledger() const {
        ue_ledger l;
        check(ue_stream_ledger(h_, &l));
        return event_vision_sdk::ledger(l);
    }
};

class reader : public handle<ue_reader, ue_reader_close> {
public:
    using handle::handle;
    static reader open(const std::string &path, const ue_open_options *options = nullptr) {
        ue_reader r;
        check(ue_open(path.c_str(), options, &r));
        return reader(r);
    }
    static reader open_memory(const void *data, size_t len, const ue_open_options *options = nullptr) {
        ue_reader r;
        check(ue_open_memory(static_cast<const uint8_t *>(data), len, options, &r));
        return reader(r);
    }
    ue_reader_info info() const {
        ue_reader_info i;
        check(ue_reader_get_info(h_, &i));
        return i;
    }
    event_vision_sdk::stream open_stream() const {
        ue_stream s;
        check(ue_stream_open(h_, &s));
        return event_vision_sdk::stream(s);
    }
    event_vision_sdk::events read() const {
        ue_events e;
        check(ue_read(h_, &e));
        return event_vision_sdk::events(e);
    }
};

inline uint64_t write(const ue_columns &view, uint16_t width, uint16_t height, const std::string &path, const char *format = nullptr, const char *input_loss_ledger = nullptr) {
    uint64_t bytes = 0;
    check(ue_write(&view, width, height, path.c_str(), format, input_loss_ledger, &bytes));
    return bytes;
}

inline ledger convert(const std::string &input, const std::string &output, const char *format = nullptr, bool allow_loss = false) {
    ue_ledger l;
    check(ue_convert(input.c_str(), output.c_str(), format, allow_loss ? 1 : 0, &l));
    return ledger(l);
}

}

#endif
