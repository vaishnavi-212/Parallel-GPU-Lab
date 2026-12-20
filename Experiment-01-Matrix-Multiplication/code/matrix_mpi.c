/* Experiment 01C: row distribution with Open MPI collectives. */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size, hostlen;
    char host[MPI_MAX_PROCESSOR_NAME];
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(host, &hostlen);

    int n = argc > 1 ? atoi(argv[1]) : 4000;
    /* Equal row blocks are required for MPI_Scatter and MPI_Gather. */
    if (n < 1 || n > 8192 || n % size != 0) {
        if (rank == 0) fprintf(stderr, "N must be 1..8192 and divisible by rank count.\n");
        MPI_Finalize();
        return 1;
    }
    int rows = n / size, block = rows * n;
    size_t count = (size_t)n * n;
    double *a = rank == 0 ? malloc(count * sizeof *a) : NULL;
    double *c = rank == 0 ? malloc(count * sizeof *c) : NULL;
    double *b = malloc(count * sizeof *b);
    double *local_a = malloc((size_t)block * sizeof *local_a);
    double *local_c = malloc((size_t)block * sizeof *local_c);
    if (!b || !local_a || !local_c || (rank == 0 && (!a || !c))) {
        fprintf(stderr, "Allocation failed on rank %d.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (rank == 0) {
        printf("MPI matrix multiplication: %d x %d, %d ranks\n", n, n, size);
        for (size_t i = 0; i < count; ++i) a[i] = b[i] = 1.0;
    }
    printf("Rank %d on %s: rows %d to %d\n", rank, host,
           rank * rows, (rank + 1) * rows - 1);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    MPI_Scatter(a, block, MPI_DOUBLE, local_a, block, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(b, (int)count, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* Each rank calculates its own rows; no result cells are shared. */
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k)
                sum += local_a[(size_t)i*n+k] * b[(size_t)k*n+j];
            local_c[(size_t)i*n+j] = sum;
        }
    }

    MPI_Gather(local_c, block, MPI_DOUBLE, c, block, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    double elapsed = MPI_Wtime() - start, max_elapsed = 0.0;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int failed = 0;
    if (rank == 0) {
        size_t errors = 0;
        for (size_t i = 0; i < count; ++i) if (c[i] != (double)n) ++errors;
        failed = errors != 0;
        printf("Execution time (collectives + computation): %.6f seconds\n", max_elapsed);
        printf("C[0][0] = %.2f\nValidation: %s (%zu elements checked)\n",
               c[0], failed ? "FAIL" : "PASS", count);
    }
    MPI_Bcast(&failed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    free(a); free(b); free(c); free(local_a); free(local_c);
    MPI_Finalize();
    return failed;
}
