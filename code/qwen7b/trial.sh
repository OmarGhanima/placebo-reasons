#!/bin/bash -l
#SBATCH -J q7-trial
#SBATCH -G a5000:1
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH -o qwen7b/trial.log
export HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PART=${SLURM_ARRAY_TASK_ID:-0} PARTS=1
venv/bin/python3 -u qwen7b/seven.py trial
