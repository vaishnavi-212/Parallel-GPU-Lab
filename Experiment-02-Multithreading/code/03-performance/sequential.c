#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define ITERATIONS 1000000000L
#define EXPECTED_SUM 499999999500.0
#define ABSOLUTE_TOLERANCE 1.0

static double monotonic_seconds(void)
{
    struct timespec time_value;
    if (clock_gettime(CLOCK_MONOTONIC, &time_value) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)time_value.tv_sec + (double)time_value.tv_nsec * 1e-9;
}

int main(void)
{
    double sum = 0.0;
    const double start = monotonic_seconds();
    for (long i = 0; i < ITERATIONS; ++i)
        sum += (double)i * 0.000001;
    const double elapsed = monotonic_seconds() - start;

    const double error = fabs(sum - EXPECTED_SUM);
    printf("Sequential sum = %.2f\n", sum);
    printf("Expected sum   = %.2f\n", EXPECTED_SUM);
    printf("Absolute error = %.6f (tolerance %.2f)\n", error, ABSOLUTE_TOLERANCE);
    printf("Execution time = %.6f seconds\n", elapsed);
    printf("Validation     = %s\n", error <= ABSOLUTE_TOLERANCE ? "PASS" : "FAIL");
    return error <= ABSOLUTE_TOLERANCE ? EXIT_SUCCESS : EXIT_FAILURE;
}
