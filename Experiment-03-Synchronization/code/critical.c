#include <omp.h>
#include <stdio.h>

#define INCREMENTS 10000000L

int main(void)
{
    long counter = 0;
    const int requested_threads = omp_get_max_threads();

    #pragma omp parallel for
    for (long i = 0; i < INCREMENTS; ++i) {
        #pragma omp critical(counter_update)
        {
            ++counter;
        }
    }

    printf("Threads           = %d\n", requested_threads);
    printf("Expected count    = %ld\n", INCREMENTS);
    printf("Actual count      = %ld\n", counter);
    return counter == INCREMENTS ? 0 : 1;
}
