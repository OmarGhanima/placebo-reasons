#!/bin/bash -l
#SBATCH -J q7-answer
#SBATCH --array=0-3
#SBATCH -G 5000_Blackwell:1
#SBATCH --mem=48G
#SBATCH -t 1-00:00:00
#SBATCH -o qwen7b/answer_%a.log
export HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PART=${SLURM_ARRAY_TASK_ID:-0} PARTS=4
venv/bin/python3 -u qwen7b/seven.py answer
