#!/bin/bash
# Runs the whole 7B experiment:  bash qwen7b/go.sh [gpu name]     Safe to close the window once it says so.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
if [ "$1" != run ]; then
  if [ -e qwen7b/started ]; then echo "Already started. Use: bash qwen7b/check.sh"; exit 1; fi
  sha256sum -c --quiet qwen7b/files.sha256 || { echo "STOPPED: files are not the tested ones"; exit 1; }
  touch qwen7b/started; command -v keep-job >/dev/null && keep-job 30 </dev/null
  nohup bash qwen7b/go.sh run "${1:-5000_Blackwell}" > qwen7b/go.log 2>&1 </dev/null &
  sleep 6; cat qwen7b/go.log; echo "Working in the background. You can close this window. To look: bash qwen7b/check.sh"; exit
fi
GPU=$2; stop() { echo "STOPPED: $1"; rm -f qwen7b/started; exit 1; }
mkdir -p tmp; rm -rf pipcache; export TMPDIR=$PWD/tmp HF_HOME=$PWD/hf; unset HF_HUB_OFFLINE
G=$(du -s --block-size=1G . | cut -f1); echo "Using $G GB of 100 now"
if [ "$G" -gt 74 ]; then  # needs about 22 GB more. These three are public and can be downloaded again
  rm -rf hf/hub/models--HuggingFaceTB--SmolLM3-3B-Base hf/hub/models--ibm-granite--granite-3.3-2b-base hf/hub/models--Qwen--Qwen2.5-3B
  G=$(du -s --block-size=1G . | cut -f1); echo "Removed the three small base models to make room. Using $G GB"
fi
[ $((G - $(du -s --block-size=1G hf/hub/models--Qwen--Qwen2.5-7B 2>/dev/null | cut -f1) + 0)) -le 76 ] || stop "not enough space, $G GB used"
echo "Downloading Qwen2.5-7B (about 15 GB)"; venv/bin/python3 qwen7b/seven.py get || stop "download"
sub() { sbatch "$@" | grep -oE '[0-9]+' | tail -1; }
T=$(sub -G $GPU:1 qwen7b/trial.sh); [ -n "$T" ] || stop "could not start the trial on $GPU"
A=$(sub -G $GPU:1 --dependency=afterok:$T qwen7b/train.sh); [ -n "$A" ] || stop "training was not accepted (trial $T is running)"
B=$(sub -G $GPU:1 --dependency=afterok:$A qwen7b/answer.sh); [ -n "$B" ] || stop "answering was not accepted (training $A is queued)"
C=$(sub --dependency=afterok:$B qwen7b/grade.sh); D=$(sub --dependency=afterok:$B qwen7b/sort.sh); [ -n "$C" ] && [ -n "$D" ] || stop "grading was not accepted (training $A is queued)"
E=$(sub --dependency=afterok:$C:$D qwen7b/report.sh); [ -n "$E" ] || stop "the report was not accepted (the rest is queued)"
echo "STARTED on $GPU: trial $T, train $A, answer $B, grade $C, sort $D, report $E"
