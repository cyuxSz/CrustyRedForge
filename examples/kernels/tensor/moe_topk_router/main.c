#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOP_K 4

static void moe_topk(const uint8_t *frame, size_t len, float out[TOP_K * 2]) {
    for (int i = 0; i < TOP_K * 2; i++) out[i] = 0.0f;
    if (len < 4) return;
    size_t n = (len - 4) / 4;
    if (n > 256) n = 256;
    if (n == 0) return;

    float top_v[TOP_K];
    uint32_t top_i[TOP_K];
    for (int i = 0; i < TOP_K; i++) {
        top_v[i] = -INFINITY;
        top_i[i] = UINT32_MAX;
    }

    for (size_t idx = 0; idx < n; idx++) {
        const uint8_t *p = frame + 4 + idx * 4;
        uint32_t bits = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                        ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        float raw;
        memcpy(&raw, &bits, 4);
        float v = isfinite(raw) ? (raw < -80.0f ? -80.0f : (raw > 80.0f ? 80.0f : raw)) : -80.0f;
        uint32_t uidx = (uint32_t)idx;
        if (v > top_v[TOP_K - 1] || (v == top_v[TOP_K - 1] && uidx < top_i[TOP_K - 1])) {
            int pos = TOP_K - 1;
            while (pos > 0 && (v > top_v[pos - 1] || (v == top_v[pos - 1] && uidx < top_i[pos - 1]))) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                pos--;
            }
            top_v[pos] = v;
            top_i[pos] = uidx;
        }
    }

    size_t take = n < TOP_K ? n : TOP_K;
    float max_v = top_v[0];
    float sum_exp = 0.0f;
    float exps[TOP_K] = {0};
    for (size_t i = 0; i < take; i++) {
        out[i] = (float)top_i[i];
        float e = expf(top_v[i] - max_v);
        exps[i] = e;
        sum_exp += e;
    }
    if (sum_exp > 0.0f) {
        float inv = 1.0f / sum_exp;
        for (size_t i = 0; i < take; i++) {
            out[TOP_K + i] = exps[i] * inv;
        }
    }
}

int main(void) {
    static char in_buf[65536];
    static char out_buf[65536];
    setvbuf(stdin, in_buf, _IOFBF, sizeof(in_buf));
    setvbuf(stdout, out_buf, _IOFBF, sizeof(out_buf));

    uint8_t *payload = NULL;
    size_t cap = 0;
    uint8_t hdr[4];
    uint8_t out_bytes[4 + TOP_K * 8];
    uint32_t out_len = TOP_K * 8;
    out_bytes[0] = (uint8_t)(out_len & 0xFFu);
    out_bytes[1] = (uint8_t)((out_len >> 8) & 0xFFu);
    out_bytes[2] = (uint8_t)((out_len >> 16) & 0xFFu);
    out_bytes[3] = (uint8_t)((out_len >> 24) & 0xFFu);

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
        float res[TOP_K * 2];
        moe_topk(payload, (size_t)len, res);
        for (int i = 0; i < TOP_K * 2; i++) {
            uint32_t bits;
            memcpy(&bits, &res[i], 4);
            out_bytes[4 + i * 4] = (uint8_t)(bits & 0xFFu);
            out_bytes[5 + i * 4] = (uint8_t)((bits >> 8) & 0xFFu);
            out_bytes[6 + i * 4] = (uint8_t)((bits >> 16) & 0xFFu);
            out_bytes[7 + i * 4] = (uint8_t)((bits >> 24) & 0xFFu);
        }
        if (fwrite(out_bytes, 1, sizeof(out_bytes), stdout) != sizeof(out_bytes)) {
            free(payload);
            return 1;
        }
    }
    free(payload);
    return fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;
}
