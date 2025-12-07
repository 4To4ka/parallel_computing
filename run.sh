#!/bin/bash

# run.sh — submit CUDA+MPI runs to IBM Spectrum LSF with GPU support

# Matrix of test cases
Ns=(128 256)
PROCS_128=(1 2 4 8 10 16 20)
PROCS_256=(1 2 4 8 10 16 20)
LXs=(1.0 3.14159265359)
K=20

# Tau per N
tau_128=0.0001
tau_256=0.0005

# Number of repeated runs per test case (override with: RUNS=3 ./run.sh)
RUNS=${RUNS:-10}

submit_case() {
    local N=$1
    local Lx=$2
    local procs=$3
    local tau=$4
    local run=$5
    
    # Unique job name and outputs (include run index and job id)
    local name="cuda_N${N}_Lx${Lx}_P${procs}_r${run}"
    local out="cuda_${N}_${Lx}_${procs}_r${run}_%J.out"
    
    bsub -J "$name" \
         -n "$procs" \
         -gpu "num=1:mode=exclusive_process" \
         -R "span[hosts=1]" \
         -W 00:30 \
         -o "$out" \
         -e "${out/.out/.err}" \
         "mpirun -np $procs ./cuda $N $K $Lx $Lx $Lx $tau"
}

for N in "${Ns[@]}"; do
    if [ "$N" -eq 128 ]; then
        tau=$tau_128
        procs_arr=("${PROCS_128[@]}")
    else
        tau=$tau_256
        procs_arr=("${PROCS_256[@]}")
    fi
    
    for Lx in "${LXs[@]}"; do
        for procs in "${procs_arr[@]}"; do
            for run in $(seq 1 "$RUNS"); do
                submit_case "$N" "$Lx" "$procs" "$tau" "$run"
            done
        done
    done
done

echo "Submitted $RUNS runs per case; outputs: cuda_<N>_<Lx>_<procs>_r<run>_%J.out"

