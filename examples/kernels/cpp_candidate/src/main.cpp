#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

// Bit-exact C++20 reference kernel matching examples/kernels/rust_baseline/src/main.rs.
// Passes Gate 1 under Clang++ ASan+UBSan and Gate 2 under -O3 -DNDEBUG -s with zero warnings.

static inline uint32_t read_u32_le(const uint8_t b[4]) noexcept {
    return static_cast<uint32_t>(b[0]) |
           (static_cast<uint32_t>(b[1]) << 8) |
           (static_cast<uint32_t>(b[2]) << 16) |
           (static_cast<uint32_t>(b[3]) << 24);
}

static inline void write_u32_le(uint8_t out[4], uint32_t v) noexcept {
    out[0] = static_cast<uint8_t>(v & 0xFFu);
    out[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    out[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    out[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static inline void write_u64_le(uint8_t out[8], uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

static void process_frame(const uint8_t* frame, size_t len, uint8_t out[24]) noexcept {
    uint64_t count = 0;
    uint64_t sum = 0;
    uint64_t hash = 0xCBF29CE484222325ULL;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

    size_t pos = 0;
    while (pos < len) {
        size_t end = pos;
        while (end < len && frame[end] != static_cast<uint8_t>(';') &&
               frame[end] != static_cast<uint8_t>('\n')) {
            ++end;
        }
        if (end > pos) {
            const auto* eq = static_cast<const uint8_t*>(
                std::memchr(frame + pos, '=', end - pos));
            if (eq != nullptr) {
                const size_t key_len = static_cast<size_t>(eq - (frame + pos));
                if (key_len > 0) {
                    ++count;
                    for (size_t k = 0; k < key_len; ++k) {
                        hash ^= static_cast<uint64_t>(frame[pos + k]);
                        hash *= 0x00000100000001B3ULL;
                    }
                    const uint8_t* val = eq + 1;
                    const size_t val_len = static_cast<size_t>((frame + end) - val);
                    if (val_len > 0) {
                        uint64_t acc = 0;
                        bool ok = true;
                        for (size_t j = 0; j < val_len; ++j) {
                            const uint8_t c = val[j];
                            if (c < static_cast<uint8_t>('0') || c > static_cast<uint8_t>('9')) {
                                ok = false;
                                break;
                            }
                            const uint64_t d = static_cast<uint64_t>(c - static_cast<uint8_t>('0'));
                            if (acc > (kMaxU64 - d) / 10ULL) {
                                ok = false;
                                break;
                            }
                            acc = acc * 10ULL + d;
                        }
                        if (ok) {
                            sum += acc;
                        }
                    }
                }
            }
        }
        pos = end + 1;
    }

    write_u64_le(out, count);
    write_u64_le(out + 8, sum);
    write_u64_le(out + 16, hash);
}

int main() {
    static uint8_t in_buf[65536];
    static uint8_t out_buf[65536];
    std::setvbuf(stdin, reinterpret_cast<char*>(in_buf), _IOFBF, sizeof(in_buf));
    std::setvbuf(stdout, reinterpret_cast<char*>(out_buf), _IOFBF, sizeof(out_buf));

    std::vector<uint8_t> frame;
    frame.reserve(4096);

    uint8_t len_bytes[4];
    uint8_t out_frame[28];
    write_u32_le(out_frame, 24u);

    for (;;) {
        const size_t got = std::fread(len_bytes, 1, 4, stdin);
        if (got == 0) {
            break;
        }
        if (got != 4) {
            return 1;
        }
        const uint32_t len = read_u32_le(len_bytes);
        frame.resize(len);
        if (len > 0 && std::fread(frame.data(), 1, len, stdin) != len) {
            return 1;
        }
        process_frame(frame.data(), len, out_frame + 4);
        if (std::fwrite(out_frame, 1, 28, stdout) != 28) {
            return 1;
        }
    }

    std::fflush(stdout);
    return 0;
}
