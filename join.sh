#!/bin/bash

# join.sh — parse cuda_*_r*.out, aggregate ALL CUDA statistics in TSV format

shopt -s nullglob

tmp=$(mktemp)

# Collect raw values from each run
for f in cuda_*_*_*_r*.out; do
    [ -f "$f" ] || continue
    
    N=$(echo "$f" | sed -E 's/^cuda_([0-9]+)_.*/\1/')
    Lx=$(echo "$f" | sed -E 's/^cuda_[0-9]+_([0-9.]+).*/\1/')
    Procs=$(echo "$f" | sed -E 's/^cuda_[0-9]+_[0-9.]+_([0-9]+)_.*/\1/')
    
    # Main metrics
    MaxError=$(grep -m1 "max_error=" "$f" | sed -E 's/.*max_error=([0-9eE.+-]+).*/\1/')
    InitTime=$(grep -m1 "timing_init_s=" "$f" | sed -E 's/.*timing_init_s=([0-9.]+).*/\1/')
    StepTime=$(grep -m1 "timing_step_s=" "$f" | sed -E 's/.*timing_step_s=([0-9.]+).*/\1/')
    ErrTime=$(grep -m1 "timing_err_s=" "$f" | sed -E 's/.*timing_err_s=([0-9.]+).*/\1/')
    TotalTime=$(grep -m1 "timing_total_s=" "$f" | sed -E 's/.*timing_total_s=([0-9.]+).*/\1/')
    
    # Initialization breakdown
    InitMalloc=$(grep -m1 "init_malloc_s=" "$f" | sed -E 's/.*init_malloc_s=([0-9.]+).*/\1/')
    InitMemset=$(grep -m1 "init_memset_s=" "$f" | sed -E 's/.*init_memset_s=([0-9.]+).*/\1/')
    InitKernel=$(grep -m1 "init_kernel_s=" "$f" | sed -E 's/.*init_kernel_s=([0-9.]+).*/\1/')
    InitBC=$(grep -m1 "init_bc_s=" "$f" | sed -E 's/.*init_bc_s=([0-9.]+).*/\1/')
    InitLaplacian=$(grep -m1 "init_laplacian_s=" "$f" | sed -E 's/.*init_laplacian_s=([0-9.]+).*/\1/')
    InitFirstStep=$(grep -m1 "init_first_step_s=" "$f" | sed -E 's/.*init_first_step_s=([0-9.]+).*/\1/')
    
    # Kernel times
    KernelLaplacian=$(grep -m1 "kernel_laplacian_s=" "$f" | sed -E 's/.*kernel_laplacian_s=([0-9.]+).*/\1/')
    KernelTimestep=$(grep -m1 "kernel_timestep_s=" "$f" | sed -E 's/.*kernel_timestep_s=([0-9.]+).*/\1/')
    KernelBC=$(grep -m1 "kernel_bc_s=" "$f" | sed -E 's/.*kernel_bc_s=([0-9.]+).*/\1/')
    
    # Communication and GPU transfers
    MPIComm=$(grep -m1 "mpi_comm_s=" "$f" | sed -E 's/.*mpi_comm_s=([0-9.]+).*/\1/')
    GPUH2D=$(grep -m1 "gpu_h2d_s=" "$f" | sed -E 's/.*gpu_h2d_s=([0-9.]+).*/\1/')
    GPUD2H=$(grep -m1 "gpu_d2h_s=" "$f" | sed -E 's/.*gpu_d2h_s=([0-9.]+).*/\1/')
    
    # Error computation
    ErrKernel=$(grep -m1 "err_kernel_s=" "$f" | sed -E 's/.*err_kernel_s=([0-9.]+).*/\1/')
    ErrD2H=$(grep -m1 "err_d2h_s=" "$f" | sed -E 's/.*err_d2h_s=([0-9.]+).*/\1/')
    ErrReduce=$(grep -m1 "err_reduce_s=" "$f" | sed -E 's/.*err_reduce_s=([0-9.]+).*/\1/')
    
    if [ -n "$N" ] && [ -n "$Lx" ] && [ -n "$Procs" ] && [ -n "$TotalTime" ]; then
        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
            "$N" "$Lx" "$Procs" "$MaxError" "$TotalTime" "$InitTime" "$StepTime" "$ErrTime" \
            "$InitMalloc" "$InitMemset" "$InitKernel" "$InitBC" "$InitLaplacian" "$InitFirstStep" \
            "$KernelLaplacian" "$KernelTimestep" "$KernelBC" \
            "$MPIComm" "$GPUH2D" "$GPUD2H" \
            "$ErrKernel" "$ErrD2H" "$ErrReduce" >> "$tmp"
    fi
done

# Output TSV format
{
    # Header row
    printf "N\tLx\tProcs\tMaxError\t"
    printf "TotalTime\tInitTime\tStepTime\tErrTime\t"
    printf "InitMalloc\tInitMemset\tInitKernel\tInitBC\tInitLaplacian\tInitFirstStep\t"
    printf "KernelLaplacian\tKernelTimestep\tKernelBC\t"
    printf "MPIComm\tGPU_H2D\tGPU_D2H\t"
    printf "ErrKernel\tErrD2H\tErrReduce\n"
    
    # Data rows - aggregate minima for all metrics
    awk -F'\t' '
    {
        key = $1 FS $2 FS $3
        if (!(key in seen)) {
            seen[key] = 1
            for (i = 4; i <= NF; i++) {
                min[key,i] = $i + 0
            }
        } else {
            for (i = 4; i <= NF; i++) {
                val = $i + 0
                if (val < min[key,i]) min[key,i] = val
            }
        }
    }
    END {
        for (k in seen) {
            split(k, a, "\t")
            printf "%s\t%s\t%s", a[1], a[2], a[3]
            # MaxError in scientific notation
            printf "\t%.2e", min[k,4]
            # All other times in scientific notation
            for (i = 5; i <= 23; i++) {
                printf "\t%.2e", min[k,i]
            }
            printf "\n"
        }
    }
    ' "$tmp" | sort -t $'\t' -k1,1n -k2,2g -k3,3n
}

rm -f "$tmp"

