#!/bin/bash -l
#SBATCH -J placebo-report
#SBATCH --mem=8G
#SBATCH -t 2:00:00
#SBATCH -o report.log
export HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 BIG_INPUT=$PWD/in BIG_OUT=$PWD/in/run/bigger TOKENIZERS_PARALLELISM=false
venv/bin/python3 -u bigger.py report
