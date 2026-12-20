/* Experiment 01A: sequential matrix multiplication. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 4000;
    if (n < 1 || n > 8192) {
        fprintf(stderr, "Matrix size must be 1..8192.\n");
        return 1;
    }
    size_t count = (size_t)n * n;
    double *a = malloc(count * sizeof *a);
    double *b = malloc(count * sizeof *b);
    double *c = malloc(count * sizeof *c);
    if (!a || !b || !c) {
        fprintf(stderr, "Memory allocation failed.\n");
        free(a); free(b); free(c);
        return 1;
    }
    for (size_t i = 0; i < count; ++i) a[i] = b[i] = 1.0;
    printf("Sequential matrix multiplication: %d x %d\n", n, n);
    double start = now();
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k)
                sum += a[(size_t)i*n+k] * b[(size_t)k*n+j];
            c[(size_t)i*n+j] = sum;
        }
    }
    double elapsed = now() - start;

    size_t errors = 0;
    for (size_t i = 0; i < count; ++i) if (c[i] != (double)n) ++errors;
    printf("Execution time (wall-clock): %.6f seconds\n", elapsed);
    printf("C[0][0] = %.2f\nValidation: %s (%zu elements checked)\n",
           c[0], errors ? "FAIL" : "PASS", count);
    free(a); free(b); free(c);
    return errors ? 1 : 0;
}
