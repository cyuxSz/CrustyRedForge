#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int8_t g_lut[256][4];

static void init_lut(void) {
    for (int b = 0; b < 256; b++) {
        for (int lane = 0; lane < 4; lane++) {
            int code = (b >> (lane * 2)) & 3;
            g_lut[b][lane] = (code == 0) ? -1 : ((code == 2) ? 1 : 0);
        }
    }
}

static uint32_t ternary_i2s_dot(const uint8_t *frame, size_t len) {
    size_t n_quads = len / 5;
    if (n_quads == 0) return 0u;
    const uint8_t *packed = frame;
    const int8_t *acts = (const int8_t *)(frame + n_quads);
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (size_t q = 0; q < n_quads; q++) {
        const int8_t *w = g_lut[packed[q]];
        size_t base = q * 4;
        a0 += (uint32_t)((int32_t)w[0] * (int32_t)acts[base]);
        a1 += (uint32_t)((int32_t)w[1] * (int32_t)acts[base + 1]);
        a2 += (uint32_t)((int32_t)w[2] * (int32_t)acts[base + 2]);
        a3 += (uint32_t)((int32_t)w[3] * (int32_t)acts[base + 3]);
    }
    return (a0 + a1) + (a2 + a3);
}

int main(void) {
    static char in_buf[65536];
    static char out_buf[65536];
    setvbuf(stdin, in_buf, _IOFBF, sizeof(in_buf));
    setvbuf(stdout, out_buf, _IOFBF, sizeof(out_buf));
    init_lut();

    uint8_t *payload = NULL;
    size_t cap = 0;
    uint8_t hdr[4];
    while (fread(hdr, 1, 4, stdin) == 4) {
        uint32_t len = (uint32_t)hdr[0] | ((uint32_t)hdr[1] << 8) |
                       ((uint32_t)hdr[2] << 16) | ((uint32_t)hdr[3] << 24);
        if ((size_t)len > cap) {
            uint8_t *tmp = (uint8_t *)realloc(payload, (size_t)len);
            if (!tmp) { free(payload); return 1; }
            payload = tmp;
            cap = (size_t)len;
        }
        if (len > 0 && fread(payload, 1, len, stdin) != len) {
            free(payload);
            return 1;
        }
        uint32_t dot = ternary_i2s_dot(payload, (size_t)len);
        uint8_t out[8] = {
            4, 0, 0, 0,
            (uint8_t)(dot & 0xFFu),
            (uint8_t)((dot >> 8) & 0xFFu),
            (uint8_t)((dot >> 16) & 0xFFu),
            (uint8_t)((dot >> 24) & 0xFFu)
        };
        if (fwrite(out, 1, sizeof(out), stdout) != sizeof(out)) {
            free(payload);
            return 1;
        }
    }
    free(payload);
    return fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;
}
