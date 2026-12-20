#include <omp.h>
#include <stdio.h>

#define INCREMENTS 10000000L
#define THREAD_CONFIGURATIONS 4

static const int thread_counts[THREAD_CONFIGURATIONS] = {1, 2, 4, 8};

typedef long (*counter_function)(int thread_count);

static long run_none(int thread_count)
{
    long counter = 0;
    #pragma omp parallel for num_threads(thread_count)
    for (long i = 0; i < INCREMENTS; ++i)
        ++counter; /* Intentionally races when the team has multiple threads. */
    return counter;
}

static long run_critical(int thread_count)
{
    long counter = 0;
    #pragma omp parallel for num_threads(thread_count)
    for (long i = 0; i < INCREMENTS; ++i) {
        #pragma omp critical(counter_update)
        {
            ++counter;
        }
    }
    return counter;
}

static long run_atomic(int thread_count)
{
    long counter = 0;
    #pragma omp parallel for num_threads(thread_count)
    for (long i = 0; i < INCREMENTS; ++i) {
        #pragma omp atomic update
        ++counter;
    }
    return counter;
}

static long run_lock(int thread_count)
{
    long counter = 0;
    omp_lock_t lock;
    omp_init_lock(&lock);
    #pragma omp parallel for num_threads(thread_count)
    for (long i = 0; i < INCREMENTS; ++i) {
        omp_set_lock(&lock);
        ++counter;
        omp_unset_lock(&lock);
    }
    omp_destroy_lock(&lock);
    return counter;
}

static int verify_team_size(int requested)
{
    int actual = 0;
    #pragma omp parallel num_threads(requested) shared(actual)
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }
    printf("Verified team size: requested=%d actual=%d\n", requested, actual);
    return actual == requested;
}

static void report_result(const char *mechanism, int threads,
                          counter_function run, int *protected_result_failed)
{
    const double start = omp_get_wtime();
    const long final_count = run(threads);
    const double elapsed = omp_get_wtime() - start;
    const int correct = final_count == INCREMENTS;
    printf("%-9s | %7d | %12ld | %-11s | %.6f\n",
           mechanism, threads, final_count, correct ? "Correct" : "INCORRECT", elapsed);
    if (!correct && run != run_none)
        *protected_result_failed = 1;
}

int main(void)
{
    omp_set_dynamic(0);

    for (int i = 0; i < THREAD_CONFIGURATIONS; ++i) {
        if (!verify_team_size(thread_counts[i])) {
            fprintf(stderr, "OpenMP did not create the requested team; benchmark aborted.\n");
            return 1;
        }
    }

    int unexpected_incorrect_result = 0;
    puts("Mechanism | Threads | Final Count  | Correctness  | Time (s)");
    puts("--------------------------------------------------------------");
    for (int i = 0; i < THREAD_CONFIGURATIONS; ++i) {
        const int threads = thread_counts[i];
        report_result("None", threads, run_none, &unexpected_incorrect_result);
        report_result("Critical", threads, run_critical, &unexpected_incorrect_result);
        report_result("Atomic", threads, run_atomic, &unexpected_incorrect_result);
        report_result("Lock", threads, run_lock, &unexpected_incorrect_result);
        puts("--------------------------------------------------------------");
    }

    printf("Expected protected count = %ld\n", INCREMENTS);
    return unexpected_incorrect_result ? 1 : 0;
}
