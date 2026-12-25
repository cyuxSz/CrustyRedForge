#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Bit-exact C11 reference kernel matching examples/kernels/rust_baseline/src/main.rs.
 * Passes Gate 1 under Clang ASan+UBSan (-O1 -g -fsanitize=address,undefined)
 * and Gate 2 under -O3 -DNDEBUG -s with zero warnings.
 */

static inline uint32_t read_u32_le(const uint8_t b[4]) {
    return ((uint32_t)b[0]) |
           ((uint32_t)b[1] << 8) |
           ((uint32_t)b[2] << 16) |
           ((uint32_t)b[3] << 24);
}

static inline void write_u32_le(uint8_t out[4], uint32_t v) {
    out[0] = (uint8_t)(v & 0xFFu);
    out[1] = (uint8_t)((v >> 8) & 0xFFu);
    out[2] = (uint8_t)((v >> 16) & 0xFFu);
    out[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void write_u64_le(uint8_t out[8], uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    }
}

static void process_frame(const uint8_t *frame, size_t len, uint8_t out[24]) {
    uint64_t count = 0;
    uint64_t sum = 0;
    uint64_t hash = 0xCBF29CE484222325ULL;

    size_t pos = 0;
    while (pos < len) {
        size_t end = pos;
        while (end < len && frame[end] != (uint8_t)';' && frame[end] != (uint8_t)'\n') {
            end++;
        }
        if (end > pos) {
            const uint8_t *eq = (const uint8_t *)memchr(frame + pos, '=', end - pos);
            if (eq != NULL) {
                size_t key_len = (size_t)(eq - (frame + pos));
                if (key_len > 0) {
                    count++;
                    for (size_t k = 0; k < key_len; ++k) {
                        hash ^= (uint64_t)frame[pos + k];
                        hash *= 0x00000100000001B3ULL;
                    }
                    const uint8_t *val = eq + 1;
                    size_t val_len = (size_t)((frame + end) - val);
                    if (val_len > 0) {
                        uint64_t acc = 0;
                        int ok = 1;
                        for (size_t j = 0; j < val_len; ++j) {
                            uint8_t c = val[j];
                            if (c < (uint8_t)'0' || c > (uint8_t)'9') {
                                ok = 0;
                                break;
                            }
                            uint64_t d = (uint64_t)(c - (uint8_t)'0');
                            if (acc > (UINT64_MAX - d) / 10ULL) {
                                ok = 0;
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

int main(void) {
    static uint8_t in_buf[65536];
    static uint8_t out_buf[65536];
    setvbuf(stdin, (char *)in_buf, _IOFBF, sizeof(in_buf));
    setvbuf(stdout, (char *)out_buf, _IOFBF, sizeof(out_buf));

    size_t cap = 4096;
    uint8_t *frame = (uint8_t *)malloc(cap);
    if (frame == NULL) {
        return 1;
    }

    uint8_t len_bytes[4];
    uint8_t out_frame[28];
    write_u32_le(out_frame, 24u);

    for (;;) {
        size_t got = fread(len_bytes, 1, 4, stdin);
        if (got == 0) {
            break;
        }
        if (got != 4) {
            free(frame);
            return 1;
        }
        uint32_t len = read_u32_le(len_bytes);
        if ((size_t)len > cap) {
            uint8_t *grown = (uint8_t *)realloc(frame, (size_t)len);
            if (grown == NULL) {
                free(frame);
                return 1;
            }
            frame = grown;
            cap = (size_t)len;
        }
        if (len > 0 && fread(frame, 1, (size_t)len, stdin) != (size_t)len) {
            free(frame);
            return 1;
        }
        process_frame(frame, (size_t)len, out_frame + 4);
        if (fwrite(out_frame, 1, 28, stdout) != 28) {
            free(frame);
            return 1;
        }
    }

    fflush(stdout);
    free(frame);
    return 0;
}
