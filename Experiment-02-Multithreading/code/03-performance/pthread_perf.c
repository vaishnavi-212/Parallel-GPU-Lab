#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ITERATIONS 1000000000L
#define EXPECTED_SUM 499999999500.0
#define ABSOLUTE_TOLERANCE 1.0

typedef struct {
    int thread_id;
    int thread_count;
    double partial_sum;
} ThreadData;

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

static void *compute_range(void *argument)
{
    ThreadData *data = (ThreadData *)argument;
    const long chunk = ITERATIONS / data->thread_count;
    const long begin = (long)data->thread_id * chunk;
    const long end = data->thread_id == data->thread_count - 1
        ? ITERATIONS : begin + chunk;

    double sum = 0.0;
    for (long i = begin; i < end; ++i)
        sum += (double)i * 0.000001;
    data->partial_sum = sum;
    return NULL;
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

    pthread_t threads[16];
    ThreadData data[16];
    int created = 0;
    const double start = monotonic_seconds();

    for (int i = 0; i < thread_count; ++i) {
        data[i].thread_id = i;
        data[i].thread_count = thread_count;
        data[i].partial_sum = 0.0;
        const int status = pthread_create(&threads[i], NULL, compute_range, &data[i]);
        if (status != 0) {
            fprintf(stderr, "pthread_create: %s\n", strerror(status));
            for (int j = 0; j < created; ++j)
                pthread_join(threads[j], NULL);
            return EXIT_FAILURE;
        }
        ++created;
    }

    for (int i = 0; i < thread_count; ++i) {
        const int status = pthread_join(threads[i], NULL);
        if (status != 0) {
            fprintf(stderr, "pthread_join: %s\n", strerror(status));
            return EXIT_FAILURE;
        }
    }

    double total = 0.0;
    for (int i = 0; i < thread_count; ++i)
        total += data[i].partial_sum;
    const double elapsed = monotonic_seconds() - start;
    const double error = fabs(total - EXPECTED_SUM);

    printf("Pthreads sum   = %.2f\n", total);
    printf("Expected sum   = %.2f\n", EXPECTED_SUM);
    printf("Threads        = %d\n", thread_count);
    printf("Absolute error = %.6f (tolerance %.2f)\n", error, ABSOLUTE_TOLERANCE);
    printf("Execution time = %.6f seconds\n", elapsed);
    printf("Validation     = %s\n", error <= ABSOLUTE_TOLERANCE ? "PASS" : "FAIL");
    return error <= ABSOLUTE_TOLERANCE ? EXIT_SUCCESS : EXIT_FAILURE;
}
