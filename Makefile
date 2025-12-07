ARCH = sm_35
HOST_COMP = mpicc
NVCC = nvcc

NVCC_FLAGS = -O3 -arch=$(ARCH) -std=c++11
MPI_INCLUDE = -I/opt/ibm/spectrum_mpi/include
MPI_LIB = -L/opt/ibm/spectrum_mpi/lib -lmpi_ibm

TARGET = cuda
SRC = cuda.cu

# Default target
all: $(TARGET)

# Build rule
$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) $(MPI_INCLUDE) $(MPI_LIB) $(SRC) -o $(TARGET)

# Clean rule
clean:
	rm -f $(TARGET)

# Run with example parameters
run: $(TARGET)
	mpirun -np 4 ./$(TARGET) 128 100 1.0 1.0 1.0 0.01

# Phony targets
.PHONY: all clean run
