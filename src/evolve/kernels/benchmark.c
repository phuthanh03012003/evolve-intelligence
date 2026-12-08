#define _POSIX_C_SOURCE 200809L

#include "matmul.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int parse_unsigned(const char *text, unsigned long max, unsigned long *value) {
    char *end;
    errno = 0;
    if (text[0] < '0' || text[0] > '9') {
        return 0;
    }
    *value = strtoul(text, &end, 10);
    return errno == 0 && *end == '\0' && *value <= max;
}

static double sample(uint32_t *state) {
    *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
    return (double)(*state >> 8) / 8388608.0 - 1.0;
}

static int matches(size_t count, const double *actual, const double *expected,
                   const char *variant) {
    for (size_t i = 0; i < count; ++i) {
        double tolerance = 1e-10 + 1e-9 * fabs(expected[i]);
        if (!isfinite(actual[i]) || !isfinite(expected[i]) ||
            fabs(actual[i] - expected[i]) > tolerance) {
            fprintf(stderr, "INCORRECT: %s at element %zu (%.17g versus %.17g)\n",
                    variant, i, actual[i], expected[i]);
            return 0;
        }
    }
    return 1;
}

static uint64_t monotonic_ns(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

static int run(matmul_fn kernel, const char *variant, size_t n, const double *a,
               const double *b, double *output, const double *expected,
               unsigned long repetition, int timed, unsigned order) {
    memset(output, 0, n * n * sizeof(*output));
    uint64_t start = timed ? monotonic_ns() : 0;
    kernel(n, a, b, output);
    uint64_t elapsed = timed ? monotonic_ns() - start : 0;
    if (!matches(n * n, output, expected, variant)) {
        return 0;
    }
    if (timed) {
        printf("%lu,%u,%s,%" PRIu64 "\n", repetition, order, variant, elapsed);
    }
    return 1;
}

int main(int argc, char **argv) {
    unsigned long n, seed, warmups, repeats;
    if ((argc != 5 && argc != 6) || !parse_unsigned(argv[1], 2048, &n) || n == 0 ||
        !parse_unsigned(argv[2], UINT32_MAX, &seed) ||
        !parse_unsigned(argv[3], 100, &warmups) ||
        !parse_unsigned(argv[4], 100, &repeats) || repeats == 0 ||
        (argc == 6 && strcmp(argv[5], "candidate") && strcmp(argv[5], "baseline"))) {
        fputs("Expected: size (1..2048), uint32 seed, warmups (0..100), repeats (1..100)\n",
              stderr);
        return EXIT_FAILURE;
    }

    size_t count = n * n;
    double *storage = calloc(4 * count, sizeof(*storage));
    if (!storage) {
        perror("calloc");
        return 21;
    }
    double *a = storage;
    double *b = a + count;
    double *expected = b + count;
    double *output = expected + count;
    uint32_t state = (uint32_t)seed;
    for (size_t i = 0; i < count; ++i) {
        a[i] = sample(&state);
        b[i] = sample(&state);
    }
    matmul_reference(n, a, b, expected);

    if (argc == 6) {
        int baseline = strcmp(argv[5], "baseline") == 0;
        matmul_fn kernel = baseline ? matmul_reference : matmul_candidate;
        const char *variant = baseline ? "baseline" : "candidate";
        int valid = run(kernel, variant, n, a, b, output, expected, 0, 0, 0);
        for (unsigned long i = 0; valid && i < warmups + repeats; ++i) {
            int timed = i >= warmups;
            valid = run(kernel, variant, n, a, b, output, expected,
                        timed ? i - warmups + 1 : 0, timed, 1);
        }
        free(storage);
        return valid ? EXIT_SUCCESS : 20;
    }

    const matmul_fn kernels[] = {matmul_reference, matmul_candidate};
    const char *variants[] = {"reference_ijk", "candidate_ikj"};
    int valid = run(matmul_candidate, variants[1], n, a, b, output, expected, 0, 0, 0);
    for (unsigned long i = 0; valid && i < warmups + repeats; ++i) {
        int timed = i >= warmups;
        unsigned long repetition = timed ? i - warmups + 1 : 0;
        unsigned first = (unsigned)(i % 2);
        unsigned second = 1 - first;
        valid = run(kernels[first], variants[first], n, a, b, output, expected,
                    repetition, timed, 1) &&
                run(kernels[second], variants[second], n, a, b, output, expected,
                    repetition, timed, 2);
    }
    free(storage);
    return valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
