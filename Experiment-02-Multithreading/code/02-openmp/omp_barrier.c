#include <omp.h>
#include <stdio.h>

int main(void)
{
    omp_set_dynamic(0);
    omp_set_num_threads(4);

    #pragma omp parallel
    {
        const int thread_id = omp_get_thread_num();
        printf("Thread %d completed Stage 1\n", thread_id);

        /* No thread can print Stage 2 until all Stage 1 calls have completed. */
        #pragma omp barrier

        printf("Thread %d started Stage 2\n", thread_id);
    }
    return 0;
}
