#include <omp.h>
#include <stdio.h>

int main(void)
{
    #pragma omp parallel
    {
        const int thread_id = omp_get_thread_num();
        const int team_size = omp_get_num_threads();
        printf("Hello from thread %d of %d\n", thread_id, team_size);
    }
    return 0;
}
