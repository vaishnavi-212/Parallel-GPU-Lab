/* Experiment 01B: shared-memory matrix multiplication using OpenMP. */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 4000;
    int requested = argc > 2 ? atoi(argv[2]) : omp_get_max_threads();
    if (n < 1 || n > 8192 || requested < 1 || requested > 256) {
        fprintf(stderr, "Use a size of 1..8192 and 1..256 threads.\n");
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
    omp_set_dynamic(0);
    int actual = 0;
    printf("OpenMP matrix multiplication: %d x %d\n", n, n);
    double start = omp_get_wtime();
    #pragma omp parallel num_threads(requested)
    {
        #pragma omp single
        actual = omp_get_num_threads();

        /* Each thread computes distinct rows of C. A and B are read-only. */
        #pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double sum = 0.0;
                for (int k = 0; k < n; ++k)
                    sum += a[(size_t)i*n+k] * b[(size_t)k*n+j];
                c[(size_t)i*n+j] = sum;
            }
        }
    }
    double elapsed = omp_get_wtime() - start;
    size_t errors = 0;
    for (size_t i = 0; i < count; ++i) if (c[i] != (double)n) ++errors;
    printf("Threads: %d\nExecution time (wall-clock): %.6f seconds\n", actual, elapsed);
    printf("C[0][0] = %.2f\nValidation: %s (%zu elements checked)\n",
           c[0], errors ? "FAIL" : "PASS", count);
    free(a); free(b); free(c);
    return errors ? 1 : 0;
}
