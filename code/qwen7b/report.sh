#!/bin/bash -l
#SBATCH -J q7-report
#SBATCH --mem=8G
#SBATCH -t 2:00:00
#SBATCH -o qwen7b/report.log
export HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PART=${SLURM_ARRAY_TASK_ID:-0} PARTS=1
venv/bin/python3 -u qwen7b/seven.py report
