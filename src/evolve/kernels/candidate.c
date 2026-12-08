#include "matmul.h"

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
