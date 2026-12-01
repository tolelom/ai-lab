#include <algorithm>
#include <vector>

#include <immintrin.h>

namespace {

constexpr int ROWS = 6;
constexpr int COLS = 16;
constexpr int DEPTH = 256;

int round_up(int value, int step) {
    return (value + step - 1) / step * step;
}

__attribute__((target("avx2,fma")))
void micro_kernel(int depth, const float* a, int a_stride,
                  const float* b_panel, float* c, int c_stride,
                  bool accumulate) {
    __m256 sums[ROWS][2];
    for (int r = 0; r < ROWS; ++r) {
        if (accumulate) {
            sums[r][0] = _mm256_loadu_ps(c + r * c_stride);
            sums[r][1] = _mm256_loadu_ps(c + r * c_stride + 8);
        } else {
            sums[r][0] = _mm256_setzero_ps();
            sums[r][1] = _mm256_setzero_ps();
        }
    }
    for (int p = 0; p < depth; ++p) {
        const __m256 b_low = _mm256_loadu_ps(b_panel + p * COLS);
        const __m256 b_high = _mm256_loadu_ps(b_panel + p * COLS + 8);
        for (int r = 0; r < ROWS; ++r) {
            const __m256 a_value = _mm256_broadcast_ss(a + r * a_stride + p);
            sums[r][0] = _mm256_fmadd_ps(a_value, b_low, sums[r][0]);
            sums[r][1] = _mm256_fmadd_ps(a_value, b_high, sums[r][1]);
        }
    }
    for (int r = 0; r < ROWS; ++r) {
        _mm256_storeu_ps(c + r * c_stride, sums[r][0]);
        _mm256_storeu_ps(c + r * c_stride + 8, sums[r][1]);
    }
}

void pack_b(const float* b, int k, int n, int p0, int depth, int padded_n,
            float* packed) {
    for (int j0 = 0; j0 < padded_n; j0 += COLS) {
        float* panel = packed + j0 * DEPTH;
        for (int p = 0; p < depth; ++p) {
            for (int t = 0; t < COLS; ++t) {
                const int col = j0 + t;
                panel[p * COLS + t] =
                    col < n ? b[(p0 + p) * n + col] : 0.0f;
            }
        }
    }
}

}


extern "C" {

void matmul_ijk(const float* __restrict__ a, const float* __restrict__ b,
                float* __restrict__ c, int m, int k, int n, int) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < k; ++p) {
                sum += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
}

void matmul_ikj(const float* __restrict__ a, const float* __restrict__ b,
                float* __restrict__ c, int m, int k, int n, int) {
    std::fill(c, c + m * n, 0.0f);
    for (int i = 0; i < m; ++i) {
        float* c_row = c + i * n;
        for (int p = 0; p < k; ++p) {
            const float a_value = a[i * k + p];
            const float* b_row = b + p * n;
            for (int j = 0; j < n; ++j) {
                c_row[j] += a_value * b_row[j];
            }
        }
    }
}

void matmul_tiled(const float* __restrict__ a, const float* __restrict__ b,
                  float* __restrict__ c, int m, int k, int n, int block) {
    std::fill(c, c + m * n, 0.0f);
    for (int i0 = 0; i0 < m; i0 += block) {
        const int i1 = std::min(i0 + block, m);
        for (int p0 = 0; p0 < k; p0 += block) {
            const int p1 = std::min(p0 + block, k);
            for (int j0 = 0; j0 < n; j0 += block) {
                const int j1 = std::min(j0 + block, n);
                for (int i = i0; i < i1; ++i) {
                    float* c_row = c + i * n;
                    for (int p = p0; p < p1; ++p) {
                        const float a_value = a[i * k + p];
                        const float* b_row = b + p * n;
                        for (int j = j0; j < j1; ++j) {
                            c_row[j] += a_value * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

void matmul_micro(const float* __restrict__ a, const float* __restrict__ b,
                  float* __restrict__ c, int m, int k, int n, int) {
    const int padded_m = round_up(m, ROWS);
    const int padded_n = round_up(n, COLS);
    std::vector<float> a_padded(static_cast<size_t>(padded_m) * k, 0.0f);
    std::copy(a, a + static_cast<size_t>(m) * k, a_padded.begin());
    std::vector<float> c_padded(static_cast<size_t>(padded_m) * padded_n);
    std::vector<float> packed(static_cast<size_t>(DEPTH) * padded_n);

    for (int p0 = 0; p0 < k; p0 += DEPTH) {
        const int depth = std::min(DEPTH, k - p0);
        pack_b(b, k, n, p0, depth, padded_n, packed.data());
        for (int i0 = 0; i0 < padded_m; i0 += ROWS) {
            for (int j0 = 0; j0 < padded_n; j0 += COLS) {
                micro_kernel(depth, a_padded.data() + i0 * k + p0, k,
                             packed.data() + j0 * DEPTH,
                             c_padded.data() + i0 * padded_n + j0, padded_n,
                             p0 > 0);
            }
        }
    }
    for (int i = 0; i < m; ++i) {
        std::copy(c_padded.begin() + i * padded_n,
                  c_padded.begin() + i * padded_n + n, c + i * n);
    }
}

}
