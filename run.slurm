#!/bin/bash
#SBATCH --job-name=grp_10_mnist_experts
#SBATCH --output=/gpfs/projects/AMS598/class2025/Gangireddy_Suhas/Group_10_V2/slurm_logs/job-%j.out
#SBATCH --error=/gpfs/projects/AMS598/class2025/Gangireddy_Suhas/Group_10_V2/slurm_logs/job-%j.err
#SBATCH --nodes=6
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00
#SBATCH --partition=hbm-long-96core

module load mpi4py/latest

echo "Starting MPI Job with $SLURM_NTASKS tasks..."
mpirun -np $SLURM_NTASKS python -u main.py
echo "Job Complete."
