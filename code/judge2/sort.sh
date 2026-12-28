#!/bin/bash -l
#SBATCH -J placebo-judge2
#SBATCH --array=0-3
#SBATCH -G a4500:1
#SBATCH --mem=40G
#SBATCH -t 12:00:00
#SBATCH -o judge2/sort_%a.log
export HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PART=$SLURM_ARRAY_TASK_ID PARTS=4
venv/bin/python3 -u judge2/judge2.py sort
