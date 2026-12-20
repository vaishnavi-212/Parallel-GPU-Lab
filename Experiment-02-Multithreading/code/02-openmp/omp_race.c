/* Intentional data race: this program demonstrates an unprotected shared update. */
#include <omp.h>
#include <stdio.h>

#define THREAD_COUNT 4
#define INCREMENTS_PER_THREAD 100000

int main(void)
{
    long counter = 0;
    omp_set_dynamic(0);
    omp_set_num_threads(THREAD_COUNT);

    #pragma omp parallel
    {
        for (int i = 0; i < INCREMENTS_PER_THREAD; ++i)
            ++counter; /* Intentionally not atomic or critical. */
    }

    printf("Expected counter = %d\n", THREAD_COUNT * INCREMENTS_PER_THREAD);
    printf("Actual counter   = %ld\n", counter);
    puts("The actual value and scheduling order may vary because the update is unsynchronized.");
    return 0;
}
