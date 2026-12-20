#define _POSIX_C_SOURCE 200112L
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEFAULT_SIZE_MB 512ULL
#define CACHE_LINE_BYTES 64ULL
#define PASSES 4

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
    if (argc > 2) {
        fprintf(stderr, "Usage: %s [buffer-size-MB]\n", argv[0]);
        return EXIT_FAILURE;
    }
    char *end = NULL;
    const unsigned long long size_mb = argc == 2 ? strtoull(argv[1], &end, 10) : DEFAULT_SIZE_MB;
    if ((argc == 2 && (end == argv[1] || *end != '\0')) || size_mb == 0 ||
        size_mb > (unsigned long long)(SIZE_MAX / (1024ULL * 1024ULL))) {
        fprintf(stderr, "Buffer size must be a positive value that fits in size_t.\n");
        return EXIT_FAILURE;
    }
    const size_t bytes = (size_t)(size_mb * 1024ULL * 1024ULL);
    omp_set_dynamic(0);
    const int requested = omp_get_max_threads();
    if (!team_size_is_available(requested)) {
        fprintf(stderr, "OpenMP did not provide the requested team size.\n");
        return EXIT_FAILURE;
    }

    unsigned char *buffer = NULL;
    if (posix_memalign((void **)&buffer, (size_t)CACHE_LINE_BYTES, bytes) != 0) {
        perror("posix_memalign");
        return EXIT_FAILURE;
    }
    /* Main-thread first touch follows the active Linux memory policy. */
    memset(buffer, 1, bytes);

    const size_t samples_per_pass = bytes / (size_t)CACHE_LINE_BYTES;
    unsigned long long total = 0;
    const double start = omp_get_wtime();
    for (int pass = 0; pass < PASSES; ++pass) {
        unsigned long long pass_sum = 0;
        #pragma omp parallel for num_threads(requested) schedule(static) reduction(+:pass_sum)
        for (size_t offset = 0; offset < bytes; offset += (size_t)CACHE_LINE_BYTES)
            pass_sum += buffer[offset];
        total += pass_sum;
    }
    const double elapsed = omp_get_wtime() - start;
    const unsigned long long expected = (unsigned long long)samples_per_pass * PASSES;
    const int correct = total == expected;

    printf("NUMA memory sweep (first-touch placement)\n");
    printf("Buffer size       = %llu MB\n", size_mb);
    printf("Cache-line stride = %llu bytes\n", CACHE_LINE_BYTES);
    printf("Passes            = %d\n", PASSES);
    printf("Threads           = %d\n", requested);
    printf("Expected sum      = %llu\n", expected);
    printf("Actual sum        = %llu\n", total);
    printf("Correctness       = %s\n", correct ? "Correct" : "INCORRECT");
    printf("Execution time    = %.6f seconds\n", elapsed);
    free(buffer);
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
