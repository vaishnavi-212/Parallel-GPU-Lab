#include <omp.h>
#include <stdio.h>

int main(void)
{
    const int values[] = {10, 20, 30, 40, 50, 60, 70, 80};
    const int size = (int)(sizeof(values) / sizeof(values[0]));
    int total = 0;

    #pragma omp parallel for reduction(+:total)
    for (int i = 0; i < size; ++i) {
        printf("Thread %d processes values[%d] = %d\n",
               omp_get_thread_num(), i, values[i]);
        total += values[i];
    }

    printf("Total sum = %d\n", total);
    return total == 360 ? 0 : 1;
}
