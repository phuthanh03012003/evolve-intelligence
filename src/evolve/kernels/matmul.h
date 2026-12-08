#ifndef EVOLVE_MATMUL_H
#define EVOLVE_MATMUL_H

#include <stddef.h>

typedef void (*matmul_fn)(size_t n, const double *a, const double *b, double *c);

void matmul_reference(size_t n, const double *a, const double *b, double *c);
void matmul_candidate(size_t n, const double *a, const double *b, double *c);

#endif
