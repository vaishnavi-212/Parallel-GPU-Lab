#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define THREAD_COUNT 4
#define ARRAY_SIZE 8

static const int values[ARRAY_SIZE] = {10, 20, 30, 40, 50, 60, 70, 80};
static int partial_sums[THREAD_COUNT];

static void *sum_chunk(void *argument)
{
    const int thread_id = *(const int *)argument;
    const int chunk_size = ARRAY_SIZE / THREAD_COUNT;
    const int begin = thread_id * chunk_size;
    const int end = begin + chunk_size;

    for (int i = begin; i < end; ++i)
        partial_sums[thread_id] += values[i];

    printf("Thread %d partial sum = %d\n", thread_id + 1, partial_sums[thread_id]);
    return NULL;
}

int main(void)
{
    pthread_t threads[THREAD_COUNT];
    int ids[THREAD_COUNT];
    int created = 0;

    for (int i = 0; i < THREAD_COUNT; ++i) {
        ids[i] = i;
        const int status = pthread_create(&threads[i], NULL, sum_chunk, &ids[i]);
        if (status != 0) {
            fprintf(stderr, "pthread_create: %s\n", strerror(status));
            for (int j = 0; j < created; ++j)
                pthread_join(threads[j], NULL);
            return EXIT_FAILURE;
        }
        ++created;
    }

    for (int i = 0; i < THREAD_COUNT; ++i) {
        const int status = pthread_join(threads[i], NULL);
        if (status != 0) {
            fprintf(stderr, "pthread_join: %s\n", strerror(status));
            return EXIT_FAILURE;
        }
    }

    int total = 0;
    for (int i = 0; i < THREAD_COUNT; ++i)
        total += partial_sums[i];

    printf("Total sum = %d\n", total);
    return total == 360 ? EXIT_SUCCESS : EXIT_FAILURE;
}
