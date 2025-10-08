#!/bin/bash
#SBATCH --job-name=vtnet_kevin_test           # Job name
#SBATCH --output=vtnet_%j.out               # Standard output
#SBATCH --error=vtnet_%j.err                # Standard error
#SBATCH --time=10:00:00                     # Walltime
#SBATCH --ntasks=1                          # One process
#SBATCH --cpus-per-task=1                   # One CPU core
#SBATCH --mem=24G                           # RAM
#SBATCH --gres=gpu:1                        # One GPU
#SBATCH --partition=ubcml                   # Allocation partition
#SBATCH --account=ubcml                     # Allocation account
#SBATCH --mail-user=kevinsk@student.ubc.ca    # Your email
#SBATCH --mail-type=ALL                     # Notify on ALL events

# Use bash
export SHELL=/bin/bash

# Move to your code folder
cd /ubc/cs/home/k/kevinsk/projects/VTNet

# Load CUDA and activate your conda env
module load cuda/11.6
source /ubc/cs/home/k/kevinsk/miniconda3/etc/profile.d/conda.sh
conda activate vtenv

# (Optional) clear out any old checkpoints
# rm -rf ./trained/*

# Train & evaluate
echo "Starting VTNet training and evaluation"
python train_and_eval.py \
  --data-dir /ubc/cs/home/k/kevinsk/projects/VTNet/output \
  --save-dir /ubc/cs/home/k/kevinsk/projects/VTNet/trained

echo "done!"