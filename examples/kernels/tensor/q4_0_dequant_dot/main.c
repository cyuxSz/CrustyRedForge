#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float f16_to_f32(uint16_t bits) {
    uint32_t sign = ((uint32_t)(bits >> 15)) << 31;
    uint32_t exp = (uint32_t)((bits >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(bits & 0x3FFu);
    uint32_t u;
    float out;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
            memcpy(&out, &u, 4);
            return out;
        }
        uint32_t scale_bits = 0x33800000u;
        float scale;
        memcpy(&scale, &scale_bits, 4);
        out = (float)mant * scale;
        return sign ? -out : out;
    }
    if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
        memcpy(&out, &u, 4);
        return out;
    }
    u = sign | ((exp + 112u) << 23) | (mant << 13);
    memcpy(&out, &u, 4);
    return out;
}

static float q4_0_dot(const uint8_t *frame, size_t len) {
    size_t n_blocks = len / 52;
    double total = 0.0;
    for (size_t b = 0; b < n_blocks; b++) {
        const uint8_t *blk = frame + b * 52;
        uint16_t bw = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        uint16_t bx = (uint16_t)blk[18] | ((uint16_t)blk[19] << 8);
        float d_w = f16_to_f32(bw);
        float d_x = f16_to_f32(bx);
        if (!isfinite(d_w) || !isfinite(d_x)) continue;
        int32_t isum = 0;
        for (size_t j = 0; j < 16; j++) {
            uint8_t byte = blk[2 + j];
            int32_t w_lo = (int32_t)(byte & 0x0Fu) - 8;
            int32_t w_hi = (int32_t)(byte >> 4) - 8;
            int32_t x_lo = (int32_t)(int8_t)blk[20 + j];
            int32_t x_hi = (int32_t)(int8_t)blk[36 + j];
            isum += w_lo * x_lo + w_hi * x_hi;
        }
        total += (double)(d_w * d_x) * (double)isum;
    }
    return (float)total;
}

int main(void) {
    static char in_buf[65536];
    static char out_buf[65536];
    setvbuf(stdin, in_buf, _IOFBF, sizeof(in_buf));
    setvbuf(stdout, out_buf, _IOFBF, sizeof(out_buf));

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
        float val = q4_0_dot(payload, (size_t)len);
        uint32_t bits;
        memcpy(&bits, &val, 4);
        uint8_t out[8] = {
            4, 0, 0, 0,
            (uint8_t)(bits & 0xFFu),
            (uint8_t)((bits >> 8) & 0xFFu),
            (uint8_t)((bits >> 16) & 0xFFu),
            (uint8_t)((bits >> 24) & 0xFFu)
        };
        if (fwrite(out, 1, sizeof(out), stdout) != sizeof(out)) {
            free(payload);
            return 1;
        }
    }
    free(payload);
    return fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;
}
