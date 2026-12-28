#!/bin/bash -l
#SBATCH -J placebo-report2
#SBATCH --mem=8G
#SBATCH -t 1:00:00
#SBATCH -o judge2/report.log
venv/bin/python3 -u judge2/judge2.py report
