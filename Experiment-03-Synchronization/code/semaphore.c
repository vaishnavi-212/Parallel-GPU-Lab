#include <errno.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define THREAD_COUNT 2
#define INCREMENTS_PER_THREAD 100000L

static long counter = 0;
static sem_t counter_semaphore;

static void *increment_counter(void *argument)
{
    (void)argument;
    for (long i = 0; i < INCREMENTS_PER_THREAD; ++i) {
        while (sem_wait(&counter_semaphore) != 0) {
            if (errno == EINTR)
                continue;
            perror("sem_wait");
            return (void *)1;
        }
        ++counter;
        if (sem_post(&counter_semaphore) != 0) {
            perror("sem_post");
            return (void *)1;
        }
    }
    return NULL;
}

int main(void)
{
    pthread_t threads[THREAD_COUNT];
    int created = 0;
    if (sem_init(&counter_semaphore, 0, 1) != 0) {
        perror("sem_init");
        return EXIT_FAILURE;
    }

    for (int i = 0; i < THREAD_COUNT; ++i) {
        const int status = pthread_create(&threads[i], NULL, increment_counter, NULL);
        if (status != 0) {
            fprintf(stderr, "pthread_create: %s\n", strerror(status));
            for (int j = 0; j < created; ++j)
                pthread_join(threads[j], NULL);
            sem_destroy(&counter_semaphore);
            return EXIT_FAILURE;
        }
        ++created;
    }

    int worker_failed = 0;
    for (int i = 0; i < THREAD_COUNT; ++i) {
        void *thread_result = NULL;
        const int status = pthread_join(threads[i], &thread_result);
        if (status != 0 || thread_result != NULL)
            worker_failed = 1;
    }
    if (sem_destroy(&counter_semaphore) != 0) {
        perror("sem_destroy");
        worker_failed = 1;
    }

    const long expected = THREAD_COUNT * INCREMENTS_PER_THREAD;
    printf("Expected count = %ld\n", expected);
    printf("Actual count   = %ld\n", counter);
    return !worker_failed && counter == expected ? EXIT_SUCCESS : EXIT_FAILURE;
}
