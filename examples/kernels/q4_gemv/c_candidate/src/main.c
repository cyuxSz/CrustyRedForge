// Candidate of the arena: the same bytes as the llama.cpp kernel in ../ggml_baseline.
//
// Hypothesis: the baseline spends most instructions on moving lanes (its rows come in turns of 8
// bytes) and on signs (it multiplies signed by signed). With turns of 4 bytes every 32-bit lane
// belongs to one row from the start. With unsigned nibbles, `maddubs` needs no sign handling, and
// the zero point is one subtraction per block. Eight products pairs of at most 2 * 15 * 127 fit in
// 16 bits (30 480), so a block is widened to 32 bits once and not eight times.
// Safety: every index is bounded by the length checked in `process`.
// Test: SHA-256 of the output against the baseline, over the standard corpus and gen_corpus.py.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TARGET __attribute__((target("avx2,fma,f16c")))
#define CELL 144

static size_t u16(const uint8_t *p) { return (size_t)(p[0] | p[1] << 8); }

// ggml's cell (signed nibbles, turns of 8) to ours (unsigned nibbles, turns of 4).
static void repack(const uint8_t *in, uint8_t *out) {
    memcpy(out, in, 16);
    for (int i = 0; i < 16; i += 4) {
        for (int r = 0; r < 8; r++) {
            uint32_t v;
            memcpy(&v, in + 16 + (i / 8) * 64 + r * 8 + i % 8, 4);
            v ^= 0x88888888u;
            memcpy(out + 16 + i * 8 + r * 4, &v, 4);
        }
    }
}

TARGET static inline __m256i four(const uint8_t *x) {
    int32_t v;
    memcpy(&v, x, 4);
    return _mm256_set1_epi32(v);
}

// `n` inputs (at most 4) share the loads of one group.
TARGET static inline __attribute__((always_inline)) void group(const uint8_t *w, const uint8_t *x, size_t bpr,
                                                               const int32_t *zero, const float *dx, int n,
                                                               float *out, size_t stride) {
    const __m256i low = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
    __m256 total[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (size_t b = 0; b < bpr; b++, w += CELL) {
        __m256i sum[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(),
                          _mm256_setzero_si256()};
        for (int k = 0; k < 4; k++) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(w + 16 + 32 * k));
            const __m256i lo = _mm256_and_si256(v, low);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low);
            for (int p = 0; p < n; p++) {
                const uint8_t *q = x + (p * bpr + b) * 34 + 2 + 4 * k;
                const __m256i a = _mm256_maddubs_epi16(lo, four(q));
                const __m256i c = _mm256_maddubs_epi16(hi, four(q + 16));
                sum[p] = _mm256_add_epi16(sum[p], _mm256_add_epi16(a, c));
            }
        }
        const __m256 d = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)w));
        for (int p = 0; p < n; p++) {
            const __m256i z = _mm256_set1_epi32(zero[p * bpr + b]);
            const __m256 v = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(sum[p], ones), z));
            total[p] = _mm256_fmadd_ps(v, _mm256_mul_ps(d, _mm256_set1_ps(dx[p * bpr + b])), total[p]);
        }
    }
    for (int p = 0; p < n; p++) _mm256_storeu_ps(out + p * stride, total[p]);
}

// Returns the number of floats, or -1 without memory.
TARGET static long process(const uint8_t *p, size_t len, float **out, size_t *cap) {
    if (len < 12 || memcmp(p, "Q4X8", 4) != 0) return 0;
    const size_t bpr = u16(p + 4), groups = u16(p + 6), inputs = u16(p + 8);
    if (bpr == 0 || len != 12 + inputs * bpr * 34 + groups * bpr * CELL) return 0;
    const uint8_t *x = p + 12, *w = x + inputs * bpr * 34;
    const size_t floats = inputs * groups * 8, blocks = inputs * bpr;
    if (floats == 0) return 0;
    if (floats > *cap) {
        float *grown = realloc(*out, floats * sizeof(float));
        if (!grown) return -1;
        *out = grown;
        *cap = floats;
    }
    uint8_t *cells = malloc(groups * bpr * CELL);
    int32_t *zero = malloc(blocks * sizeof(int32_t));
    float *dx = malloc(blocks * sizeof(float));
    if (!cells || !zero || !dx) {
        free(cells);
        free(zero);
        free(dx);
        return -1;
    }
    for (size_t c = 0; c < groups * bpr; c++) repack(w + c * CELL, cells + c * CELL);
    for (size_t b = 0; b < blocks; b++) {
        const uint8_t *q = x + b * 34;
        int32_t s = 0;
        for (int i = 0; i < 32; i++) s += (int8_t)q[2 + i];
        zero[b] = 8 * s;
        dx[b] = _cvtsh_ss((unsigned short)u16(q));
    }
    size_t i = 0;
    for (; i + 4 <= inputs; i += 4) {
        for (size_t g = 0; g < groups; g++) {
            group(cells + g * bpr * CELL, x + i * bpr * 34, bpr, zero + i * bpr, dx + i * bpr, 4,
                  *out + (i * groups + g) * 8, groups * 8);
        }
    }
    for (; i < inputs; i++) {
        for (size_t g = 0; g < groups; g++) {
            group(cells + g * bpr * CELL, x + i * bpr * 34, bpr, zero + i * bpr, dx + i * bpr, 1,
                  *out + (i * groups + g) * 8, groups * 8);
        }
    }
    free(cells);
    free(zero);
    free(dx);
    return (long)floats;
}

int main(void) {
    uint8_t *frame = NULL;
    float *out = NULL;
    size_t frame_cap = 0, cap = 0;
    int rc = 0;
    for (;;) {
        uint8_t n[4];
        const size_t got = fread(n, 1, 4, stdin);
        if (got == 0) break;
        const size_t len = u16(n) | u16(n + 2) << 16;
        if (got != 4 || len > ((size_t)1 << 28)) {
            rc = 1;
            break;
        }
        if (len > frame_cap) {
            uint8_t *grown = realloc(frame, len);
            if (!grown) {
                rc = 1;
                break;
            }
            frame = grown;
            frame_cap = len;
        }
        if (len > 0 && fread(frame, 1, len, stdin) != len) {
            rc = 1;
            break;
        }
        const long floats = process(frame, len, &out, &cap);
        if (floats < 0) {
            rc = 1;
            break;
        }
        const uint32_t bytes = (uint32_t)floats * 4;
        if (fwrite(&bytes, 1, 4, stdout) != 4 || (bytes > 0 && fwrite(out, 1, bytes, stdout) != bytes)) {
            rc = 1;
            break;
        }
    }
    free(frame);
    free(out);
    return fflush(stdout) == 0 ? rc : 1;
}
