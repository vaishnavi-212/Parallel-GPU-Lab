#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define THREAD_COUNT 4
#define INCREMENTS_PER_THREAD 100000

static long counter = 0;
static pthread_mutex_t counter_mutex = PTHREAD_MUTEX_INITIALIZER;

static void *increment_counter(void *argument)
{
    (void)argument;
    for (int i = 0; i < INCREMENTS_PER_THREAD; ++i) {
        pthread_mutex_lock(&counter_mutex);
        ++counter;
        pthread_mutex_unlock(&counter_mutex);
    }
    return NULL;
}

int main(void)
{
    pthread_t threads[THREAD_COUNT];
    int created = 0;

    for (int i = 0; i < THREAD_COUNT; ++i) {
        const int status = pthread_create(&threads[i], NULL, increment_counter, NULL);
        if (status != 0) {
            fprintf(stderr, "pthread_create: %s\n", strerror(status));
            for (int j = 0; j < created; ++j)
                pthread_join(threads[j], NULL);
            pthread_mutex_destroy(&counter_mutex);
            return EXIT_FAILURE;
        }
        ++created;
    }

    for (int i = 0; i < THREAD_COUNT; ++i)
        pthread_join(threads[i], NULL);
    pthread_mutex_destroy(&counter_mutex);

    printf("Expected counter = %d\n", THREAD_COUNT * INCREMENTS_PER_THREAD);
    printf("Actual counter   = %ld\n", counter);
    return counter == (long)THREAD_COUNT * INCREMENTS_PER_THREAD
        ? EXIT_SUCCESS : EXIT_FAILURE;
}
