#!/bin/bash -l
#SBATCH -J placebo-grade
#SBATCH --array=0-3
#SBATCH -G a4500:1
#SBATCH --mem=40G
#SBATCH -t 12:00:00
#SBATCH -o grade_%a.log
export HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 BIG_INPUT=$PWD/in BIG_OUT=$PWD/in/run/bigger TOKENIZERS_PARALLELISM=false
PART=$SLURM_ARRAY_TASK_ID PARTS=4 venv/bin/python3 -u bigger.py grade
