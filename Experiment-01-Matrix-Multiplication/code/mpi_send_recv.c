/* Preliminary MPI communication test from the lab manual. */
#include <stdio.h>
#include <mpi.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size, hostlen;
    char host[MPI_MAX_PROCESSOR_NAME];
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(host, &hostlen);
    if (size < 2) {
        if (rank == 0) fprintf(stderr, "Run with at least two ranks.\n");
        MPI_Finalize();
        return 1;
    }
    printf("Rank %d running on %s\n", rank, host);
    int value = 10;
    if (rank == 0) {
        MPI_Send(&value, 1, MPI_INT, 1, 0, MPI_COMM_WORLD);
        printf("Rank 0 sent %d to rank 1\n", value);
    } else if (rank == 1) {
        MPI_Recv(&value, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        printf("Rank 1 received %d from rank 0\n", value);
    }
    MPI_Finalize();
    return 0;
}
