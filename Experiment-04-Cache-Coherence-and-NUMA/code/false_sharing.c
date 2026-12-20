#define _POSIX_C_SOURCE 200112L
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CACHE_LINE_BYTES 64U
#define TOTAL_INCREMENTS 100000000L

static int parse_layout(const char *text, int *stride)
{
    if (strcmp(text, "adjacent") == 0) {
        *stride = 1;
        return 1;
    }
    if (strcmp(text, "padded") == 0) {
        *stride = (int)(CACHE_LINE_BYTES / sizeof(long));
        return 1;
    }
    return 0;
}

static int team_size_is_available(int requested)
{
    int actual = 0;
    #pragma omp parallel num_threads(requested) shared(actual)
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }
    printf("Verified thread team: requested=%d actual=%d\n", requested, actual);
    return actual == requested;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <adjacent|padded>\n", argv[0]);
        return EXIT_FAILURE;
    }
    int stride = 0;
    if (!parse_layout(argv[1], &stride)) {
        fprintf(stderr, "Layout must be adjacent or padded.\n");
        return EXIT_FAILURE;
    }

    omp_set_dynamic(0);
    const int requested = omp_get_max_threads();
    if (!team_size_is_available(requested)) {
        fprintf(stderr, "OpenMP did not provide the requested team size.\n");
        return EXIT_FAILURE;
    }

    const size_t slots = (size_t)requested * (size_t)stride;
    if (slots > SIZE_MAX / sizeof(long)) {
        fprintf(stderr, "Counter allocation size overflow.\n");
        return EXIT_FAILURE;
    }
    long *counters = NULL;
    if (posix_memalign((void **)&counters, CACHE_LINE_BYTES, slots * sizeof(long)) != 0) {
        perror("posix_memalign");
        return EXIT_FAILURE;
    }
    memset(counters, 0, slots * sizeof(long));

    const long base = TOTAL_INCREMENTS / requested;
    const long remainder = TOTAL_INCREMENTS % requested;
    const double start = omp_get_wtime();
    #pragma omp parallel num_threads(requested)
    {
        const int thread_id = omp_get_thread_num();
        volatile long *my_counter = &counters[(size_t)thread_id * (size_t)stride];
        const long work = base + (thread_id == requested - 1 ? remainder : 0);
        for (long i = 0; i < work; ++i)
            ++(*my_counter);
    }
    const double elapsed = omp_get_wtime() - start;

    long total = 0;
    for (int thread_id = 0; thread_id < requested; ++thread_id)
        total += counters[(size_t)thread_id * (size_t)stride];
    const int correct = total == TOTAL_INCREMENTS;
    printf("Layout            = %s\n", stride == 1 ? "adjacent" : "padded");
    printf("Cache-line size   = %u bytes\n", CACHE_LINE_BYTES);
    printf("Threads           = %d\n", requested);
    printf("Expected total    = %ld\n", TOTAL_INCREMENTS);
    printf("Actual total      = %ld\n", total);
    printf("Correctness       = %s\n", correct ? "Correct" : "INCORRECT");
    printf("Execution time    = %.6f seconds\n", elapsed);
    free(counters);
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
