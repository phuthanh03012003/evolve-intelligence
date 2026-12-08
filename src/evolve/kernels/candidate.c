#include "matmul.h"

#ifndef EVOLVE_LOOP_ORDER
#define EVOLVE_LOOP_ORDER 1
#endif
#ifndef EVOLVE_TILE_SIZE
#define EVOLVE_TILE_SIZE 0
#endif

#if EVOLVE_TILE_SIZE > 0
#if EVOLVE_LOOP_ORDER != 1
#error "tiling is implemented for ikj only"
#endif

static size_t block_end(size_t start, size_t n) {
    const size_t end = start + EVOLVE_TILE_SIZE;
    return end < n ? end : n;
}

void matmul_candidate(size_t n, const double *a, const double *b, double *c) {
    for (size_t ii = 0; ii < n; ii += EVOLVE_TILE_SIZE) {
        for (size_t kk = 0; kk < n; kk += EVOLVE_TILE_SIZE) {
            for (size_t jj = 0; jj < n; jj += EVOLVE_TILE_SIZE) {
                for (size_t i = ii; i < block_end(ii, n); ++i) {
                    for (size_t k = kk; k < block_end(kk, n); ++k) {
                        const double factor = a[i * n + k];
                        for (size_t j = jj; j < block_end(jj, n); ++j) {
                            c[i * n + j] += factor * b[k * n + j];
                        }
                    }
                }
            }
        }
    }
}

#elif EVOLVE_LOOP_ORDER == 1

void matmul_candidate(size_t n, const double *a, const double *b, double *c) {
    for (size_t i = 0; i < n; ++i) {
        for (size_t k = 0; k < n; ++k) {
            double factor = a[i * n + k];
            for (size_t j = 0; j < n; ++j) {
                c[i * n + j] += factor * b[k * n + j];
            }
        }
    }
}

#else

#define LOOP(index) for (size_t index = 0; index < n; ++index)

void matmul_candidate(size_t n, const double *a, const double *b, double *c) {
#if EVOLVE_LOOP_ORDER == 0
    LOOP(i) LOOP(j) LOOP(k)
#elif EVOLVE_LOOP_ORDER == 2
    LOOP(j) LOOP(i) LOOP(k)
#elif EVOLVE_LOOP_ORDER == 3
    LOOP(j) LOOP(k) LOOP(i)
#elif EVOLVE_LOOP_ORDER == 4
    LOOP(k) LOOP(i) LOOP(j)
#elif EVOLVE_LOOP_ORDER == 5
    LOOP(k) LOOP(j) LOOP(i)
#else
#error "unsupported loop order"
#endif
    {
        c[i * n + j] += a[i * n + k] * b[k * n + j];
    }
}
#endif
