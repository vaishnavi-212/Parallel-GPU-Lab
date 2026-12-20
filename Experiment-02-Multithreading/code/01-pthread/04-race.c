/* Intentional data race: this program demonstrates an unsynchronized counter. */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define THREAD_COUNT 4
#define INCREMENTS_PER_THREAD 100000

static long counter = 0;

static void *increment_counter(void *argument)
{
    (void)argument;
    for (int i = 0; i < INCREMENTS_PER_THREAD; ++i)
        ++counter; /* Intentionally unprotected shared update. */
    return NULL;
}

int main(void)
{
    pthread_t threads[THREAD_COUNT];
    int created = 0;

    for (int i = 0; i < THREAD_COUNT; ++i) {
        const int status = pthread_create(&threads[i], NULL, increment_counter, NULL);
        if (status != 0) {
            fprintf(stderr, "pthread_create failed after %d threads\n", created);
            for (int j = 0; j < created; ++j)
                pthread_join(threads[j], NULL);
            return EXIT_FAILURE;
        }
        ++created;
    }
    for (int i = 0; i < THREAD_COUNT; ++i)
        pthread_join(threads[i], NULL);

    printf("Expected counter = %d\n", THREAD_COUNT * INCREMENTS_PER_THREAD);
    printf("Actual counter   = %ld\n", counter);
    puts("The actual value and scheduling order may vary because the update is unsynchronized.");
    return EXIT_SUCCESS;
}
