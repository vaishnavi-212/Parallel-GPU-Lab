#include <omp.h>
#include <stdio.h>

#define INCREMENTS 10000000L

int main(void)
{
    long counter = 0;
    const int requested_threads = omp_get_max_threads();

    /* Intentionally unsynchronized shared update: this demonstrates a race. */
    #pragma omp parallel for
    for (long i = 0; i < INCREMENTS; ++i)
        ++counter;

    printf("Requested threads = %d\n", requested_threads);
    printf("Expected count    = %ld\n", INCREMENTS);
    printf("Actual count      = %ld\n", counter);
    puts("The actual count is timing-dependent and may occasionally equal the expected count.");
    return 0;
}
