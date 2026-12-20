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
        for (int i = 0; i < INCREMENTS_PER_THREAD; ++i) {
            #pragma omp critical(counter_update)
            {
                ++counter;
            }
        }
    }

    printf("Expected counter = %d\n", THREAD_COUNT * INCREMENTS_PER_THREAD);
    printf("Actual counter   = %ld\n", counter);
    return counter == (long)THREAD_COUNT * INCREMENTS_PER_THREAD ? 0 : 1;
}
