#include <omp.h>
#include <stdio.h>

int main(void)
{
    omp_set_dynamic(0);
    omp_set_num_threads(4);

    #pragma omp parallel
    {
        const int thread_id = omp_get_thread_num();
        printf("Thread %d finished phase 1\n", thread_id);

        /* No thread can enter phase 2 until all phase-1 messages are issued. */
        #pragma omp barrier

        printf("Thread %d started phase 2\n", thread_id);
    }
    return 0;
}
