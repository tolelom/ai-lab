#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include <immintrin.h>

namespace {

constexpr int ROWS = 6;
constexpr int COLS = 16;
constexpr int DEPTH = 1024;
constexpr int GROUP = 4;

int round_up(int value, int step) {
    return (value + step - 1) / step * step;
}

__attribute__((target("avx2,avxvnni")))
void micro_kernel_int8(int depth, const uint8_t* a, int a_stride,
                       const int8_t* b_panel, int32_t* c, int c_stride,
                       bool accumulate) {
    __m256i sums[ROWS][2];
    for (int r = 0; r < ROWS; ++r) {
        if (accumulate) {
            sums[r][0] = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(c + r * c_stride));
            sums[r][1] = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(c + r * c_stride + 8));
        } else {
            sums[r][0] = _mm256_setzero_si256();
            sums[r][1] = _mm256_setzero_si256();
        }
    }
    for (int p = 0; p < depth; p += GROUP) {
        const int8_t* b_row = b_panel + p * COLS;
        const __m256i b_low =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_row));
        const __m256i b_high =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_row + 32));
        for (int r = 0; r < ROWS; ++r) {
            int32_t quad;
            std::memcpy(&quad, a + r * a_stride + p, sizeof(quad));
            const __m256i a_value = _mm256_set1_epi32(quad);
            sums[r][0] = _mm256_dpbusd_avx_epi32(sums[r][0], a_value, b_low);
            sums[r][1] = _mm256_dpbusd_avx_epi32(sums[r][1], a_value, b_high);
        }
    }
    for (int r = 0; r < ROWS; ++r) {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(c + r * c_stride), sums[r][0]);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(c + r * c_stride + 8), sums[r][1]);
    }
}

void pack_b_int8(const int8_t* b, int k, int n, int p0, int depth,
                 int padded_n, int8_t* packed) {
    for (int j0 = 0; j0 < padded_n; j0 += COLS) {
        int8_t* panel = packed + j0 * DEPTH;
        for (int p = 0; p < depth; p += GROUP) {
            for (int t = 0; t < COLS; ++t) {
                for (int q = 0; q < GROUP; ++q) {
                    const int row = p0 + p + q;
                    const int col = j0 + t;
                    panel[p * COLS + t * GROUP + q] =
                        row < k && col < n ? b[row * n + col] : 0;
                }
            }
        }
    }
}

}

extern "C" {

void matmul_int8_naive(const uint8_t* __restrict__ a,
                       const int8_t* __restrict__ b,
                       int32_t* __restrict__ c, int m, int k, int n) {
    std::fill(c, c + m * n, 0);
    for (int i = 0; i < m; ++i) {
        int32_t* c_row = c + i * n;
        for (int p = 0; p < k; ++p) {
            const int32_t a_value = a[i * k + p];
            const int8_t* b_row = b + p * n;
            for (int j = 0; j < n; ++j) {
                c_row[j] += a_value * b_row[j];
            }
        }
    }
}

void matmul_int8_vnni(const uint8_t* __restrict__ a,
                      const int8_t* __restrict__ b,
                      int32_t* __restrict__ c, int m, int k, int n) {
    const int padded_m = round_up(m, ROWS);
    const int padded_n = round_up(n, COLS);
    const int padded_k = round_up(k, GROUP);
    std::vector<uint8_t> a_padded(
        static_cast<size_t>(padded_m) * padded_k, 0);
    for (int i = 0; i < m; ++i) {
        std::copy(a + i * k, a + (i + 1) * k,
                  a_padded.begin() + i * padded_k);
    }
    std::vector<int32_t> c_padded(static_cast<size_t>(padded_m) * padded_n);
    std::vector<int8_t> packed(static_cast<size_t>(DEPTH) * padded_n);

    for (int p0 = 0; p0 < padded_k; p0 += DEPTH) {
        const int depth = std::min(DEPTH, padded_k - p0);
        pack_b_int8(b, k, n, p0, depth, padded_n, packed.data());
        for (int i0 = 0; i0 < padded_m; i0 += ROWS) {
            for (int j0 = 0; j0 < padded_n; j0 += COLS) {
                micro_kernel_int8(
                    depth, a_padded.data() + i0 * padded_k + p0, padded_k,
                    packed.data() + j0 * DEPTH,
                    c_padded.data() + i0 * padded_n + j0, padded_n, p0 > 0);
            }
        }
    }
    for (int i = 0; i < m; ++i) {
        std::copy(c_padded.begin() + i * padded_n,
                  c_padded.begin() + i * padded_n + n, c + i * n);
    }
}

}
