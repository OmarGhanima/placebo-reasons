#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/.."; tr '\r' '\n' < qwen7b/go.log | grep -E "GB|got|match|STARTED|STOPPED|retry" | cut -c1-160 | tail -6; echo; squeue -u $USER
R=qwen7b/run; n() { ls $1 2>/dev/null | wc -l; }
echo; grep -h "^TRIAL" qwen7b/trial.log 2>/dev/null; echo "trained $(n "$R/placebo_out/answers/*.json") of 15 | answered $(n "$R/bigger/answers/qwen7b/*.json") of 15 | graded $(n "$R/scores/*/*.json") of 30 | sorted $(n "$R/second_judge/*.json") of 6"
grep -h "^SAVED" qwen7b/train_*.log 2>/dev/null | tail -2; grep -hE "^JUDGE part|^FAILED|Error|not finite|CANCELLED|oom" qwen7b/*.log 2>/dev/null | grep -v "^retry" | sort -u | tail -8
if grep -q "7B VERDICT" qwen7b/report.log 2>/dev/null; then echo; echo "===== REPORT ====="; sed -n '/^Qwen2.5-7B, percent/,$p' qwen7b/report.log; fi
