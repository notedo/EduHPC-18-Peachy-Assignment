# --- Execution Parameters ---
#CORES_PER_SOCKET=$(shell lscpu | grep "Core(s) per socket" | awk '{print $$3}')
#SOCKETS_PER_NODE=$(shell lscpu | grep "Socket(s):" | awk '{print $$2}')

export OMP_NUM_THREADS=16
MPI_PROCS=8

export OMP_WAIT_POLICY=active
export OMP_DYNAMIC=false

# --- MPI Run Flags ---
MPIRUN_FLAGS = -np $(MPI_PROCS) --oversubscribe --map-by ppr:1:socket:PE=16 --bind-to core
MPI_OMP_EXTRA_CFLAGS = -O3 -march=znver1 -mtune=znver1 -ffp-contract=off -flto -funroll-loops -fno-math-errno -fno-trapping-math -DNDEBUG -Wno-unused-result
MPI_OMP_EXTRA_LIBS = -lm -flto

# Flags for CUDA code
CUDA_EXTRA_CFLAGS = -O3 -lm -arch=sm_75 -diag-suppress 1650 -Xcompiler "-Wno-unused-result"
CUDA_EXTRA_LIBS =

.SILENT: