#define _POSIX_C_SOURCE 200112L
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define COUNTER_INCREMENTS 100000000L
#define MEMORY_SIZE_MB 512ULL
#define CACHE_LINE_BYTES 64ULL
#define MEMORY_PASSES 4

static int verify_team_size(int requested)
{
    int actual = 0;
    #pragma omp parallel num_threads(requested) shared(actual)
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }
    printf("Verified OpenMP team: requested=%d actual=%d\n", requested, actual);
    return actual == requested;
}

static int run_counters(int threads, int stride, long *total, double *elapsed)
{
    const size_t slots = (size_t)threads * (size_t)stride;
    if (slots > SIZE_MAX / sizeof(long))
        return 0;
    long *counters = NULL;
    if (posix_memalign((void **)&counters, (size_t)CACHE_LINE_BYTES,
                       slots * sizeof(long)) != 0)
        return 0;
    memset(counters, 0, slots * sizeof(long));

    const long base = COUNTER_INCREMENTS / threads;
    const long remainder = COUNTER_INCREMENTS % threads;
    const double start = omp_get_wtime();
    #pragma omp parallel num_threads(threads)
    {
        const int thread_id = omp_get_thread_num();
        volatile long *own_counter = &counters[(size_t)thread_id * (size_t)stride];
        const long work = base + (thread_id == threads - 1 ? remainder : 0);
        for (long i = 0; i < work; ++i)
            ++(*own_counter);
    }
    *elapsed = omp_get_wtime() - start;

    *total = 0;
    for (int thread_id = 0; thread_id < threads; ++thread_id)
        *total += counters[(size_t)thread_id * (size_t)stride];
    free(counters);
    return 1;
}

static int run_memory_sweep(const unsigned char *buffer, size_t bytes,
                            int threads, unsigned long long *total, double *elapsed)
{
    unsigned long long sum = 0;
    const double start = omp_get_wtime();
    for (int pass = 0; pass < MEMORY_PASSES; ++pass) {
        unsigned long long pass_sum = 0;
        #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:pass_sum)
        for (size_t offset = 0; offset < bytes; offset += (size_t)CACHE_LINE_BYTES)
            pass_sum += buffer[offset];
        sum += pass_sum;
    }
    *elapsed = omp_get_wtime() - start;
    *total = sum;
    return 1;
}

int main(void)
{
    const int thread_counts[] = {1, 2, 4};
    const int strides[] = {1, (int)(CACHE_LINE_BYTES / sizeof(long))};
    const char *layouts[] = {"adjacent", "padded"};
    omp_set_dynamic(0);
    int all_correct = 1;

    puts("False-sharing comparison (100,000,000 increments total)");
    puts("Layout   | Threads | Final Count | Correctness | Time (s)");
    puts("---------------------------------------------------------");
    for (size_t t = 0; t < sizeof(thread_counts) / sizeof(thread_counts[0]); ++t) {
        const int threads = thread_counts[t];
        if (!verify_team_size(threads)) {
            fprintf(stderr, "Requested OpenMP team unavailable; stopping.\n");
            return EXIT_FAILURE;
        }
        for (int layout = 0; layout < 2; ++layout) {
            long total = 0;
            double elapsed = 0.0;
            if (!run_counters(threads, strides[layout], &total, &elapsed)) {
                fprintf(stderr, "Counter allocation failed.\n");
                return EXIT_FAILURE;
            }
            printf("%-8s | %7d | %11ld | %-11s | %.6f\n",
                   layouts[layout], threads, total,
                   total == COUNTER_INCREMENTS ? "Correct" : "INCORRECT", elapsed);
            if (total != COUNTER_INCREMENTS)
                all_correct = 0;
        }
        puts("---------------------------------------------------------");
    }

    const size_t bytes = (size_t)MEMORY_SIZE_MB * 1024U * 1024U;
    unsigned char *buffer = NULL;
    if (posix_memalign((void **)&buffer, (size_t)CACHE_LINE_BYTES, bytes) != 0) {
        perror("posix_memalign for NUMA sweep");
        return EXIT_FAILURE;
    }
    /* First-touch occurs here and obeys the process's active numactl policy. */
    memset(buffer, 1, bytes);

    const unsigned long long expected =
        (unsigned long long)(bytes / (size_t)CACHE_LINE_BYTES) * MEMORY_PASSES;
    puts("\nFirst-touch memory sweep (512 MB, four passes)");
    puts("Threads | Expected Sum | Actual Sum   | Correctness | Time (s)");
    puts("---------------------------------------------------------------");
    for (size_t t = 0; t < 2; ++t) {
        const int threads = thread_counts[t];
        unsigned long long total = 0;
        double elapsed = 0.0;
        run_memory_sweep(buffer, bytes, threads, &total, &elapsed);
        printf("%7d | %12llu | %12llu | %-11s | %.6f\n",
               threads, expected, total, total == expected ? "Correct" : "INCORRECT", elapsed);
        if (total != expected)
            all_correct = 0;
    }
    free(buffer);
    return all_correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
