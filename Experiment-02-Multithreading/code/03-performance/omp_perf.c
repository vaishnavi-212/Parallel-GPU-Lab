#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <omp.h>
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

static int parse_thread_count(const char *text)
{
    char *end = NULL;
    const long value = strtol(text, &end, 10);
    if (end == text || *end != '\0' ||
        !(value == 1 || value == 2 || value == 4 || value == 6 || value == 16))
        return 0;
    return (int)value;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <threads: 1|2|4|6|16>\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int thread_count = parse_thread_count(argv[1]);
    if (thread_count == 0) {
        fprintf(stderr, "Thread count must be one of 1, 2, 4, 6, or 16.\n");
        return EXIT_FAILURE;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(thread_count);
    double sum = 0.0;
    const double start = monotonic_seconds();

    #pragma omp parallel for reduction(+:sum)
    for (long i = 0; i < ITERATIONS; ++i)
        sum += (double)i * 0.000001;

    const double elapsed = monotonic_seconds() - start;
    const double error = fabs(sum - EXPECTED_SUM);
    printf("OpenMP sum     = %.2f\n", sum);
    printf("Expected sum   = %.2f\n", EXPECTED_SUM);
    printf("Threads        = %d\n", thread_count);
    printf("Absolute error = %.6f (tolerance %.2f)\n", error, ABSOLUTE_TOLERANCE);
    printf("Execution time = %.6f seconds\n", elapsed);
    printf("Validation     = %s\n", error <= ABSOLUTE_TOLERANCE ? "PASS" : "FAIL");
    return error <= ABSOLUTE_TOLERANCE ? EXIT_SUCCESS : EXIT_FAILURE;
}
