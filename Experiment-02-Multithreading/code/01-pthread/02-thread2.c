#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define THREAD_COUNT 4

static void *thread_function(void *argument)
{
    const int id = *(const int *)argument;
    printf("Hello from thread %d\n", id);
    return NULL;
}

int main(void)
{
    pthread_t threads[THREAD_COUNT];
    int ids[THREAD_COUNT];

    for (int i = 0; i < THREAD_COUNT; ++i) {
        ids[i] = i + 1;
        const int status = pthread_create(&threads[i], NULL, thread_function, &ids[i]);
        if (status != 0) {
            fprintf(stderr, "pthread_create for thread %d: %s\n", ids[i], strerror(status));
            for (int joined = 0; joined < i; ++joined)
                pthread_join(threads[joined], NULL);
            return EXIT_FAILURE;
        }
    }

    for (int i = 0; i < THREAD_COUNT; ++i) {
        const int status = pthread_join(threads[i], NULL);
        if (status != 0) {
            fprintf(stderr, "pthread_join for thread %d: %s\n", ids[i], strerror(status));
            return EXIT_FAILURE;
        }
    }

    puts("All four threads finished.");
    return EXIT_SUCCESS;
}
