#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *thread_function(void *argument)
{
    (void)argument;
    puts("Hello from the thread!");
    return NULL;
}

int main(void)
{
    pthread_t thread;
    int status = pthread_create(&thread, NULL, thread_function, NULL);
    if (status != 0) {
        fprintf(stderr, "pthread_create: %s\n", strerror(status));
        return EXIT_FAILURE;
    }

    status = pthread_join(thread, NULL);
    if (status != 0) {
        fprintf(stderr, "pthread_join: %s\n", strerror(status));
        return EXIT_FAILURE;
    }

    puts("Main thread finished.");
    return EXIT_SUCCESS;
}
