#!/bin/bash
#SBATCH --job-name=vtnet_kevin_test           # Job name
#SBATCH --output=vtnet_%j.out               # Standard output
#SBATCH --error=vtnet_%j.err                # Standard error
#SBATCH --time=10:00:00                     # Walltime
#SBATCH --ntasks=1                          # One process
#SBATCH --cpus-per-task=1                   # One CPU core
#SBATCH --mem=24G                           # RAM
#SBATCH --gres=gpu:1                        # One GPU
#SBATCH --partition=ubcml                   # Allocation partition
#SBATCH --account=ubcml                     # Allocation account
#SBATCH --mail-user=kevinsk@student.ubc.ca    # Your email
#SBATCH --mail-type=ALL                     # Notify on ALL events

# Use bash
export SHELL=/bin/bash

# Move to the submission directory (where you ran sbatch)
cd "$SLURM_SUBMIT_DIR"

# Load CUDA and activate your conda env
module load cuda/11.6
source /ubc/cs/home/k/kevinsk/miniconda3/etc/profile.d/conda.sh
conda activate vtenv

# Point code to the dataset root on the cluster
export AD_DATASET_ROOT="/ubc/cs/research/conati/hsriram/VTNet (Alzheimer's - ICMI 2023)/AD Dataset"

# (Optional) clear out any old checkpoints
# rm -rf ./trained/*

# Execute the notebook non-interactively and save executed copy
echo "Starting VTNet_full notebook execution"
mkdir -p trained

cd /ubc/cs/home/k/kevinsk/projects/VTNet
export PYTHONPATH=/ubc/cs/home/k/kevinsk/projects/VTNet:$PYTHONPATH
jupyter nbconvert --to notebook --execute VTNet_full.ipynb --ExecutePreprocessor.timeout=-1 --output trained/VTNet_full_executed.ipynb
echo "done!"