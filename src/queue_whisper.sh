#!/bin/zsh
# Whisper-small before fine-tuning, then with LoRA on the same 15 h as f2-lora (F3). Resumes from the last save.
cd "${0:A:h}/.."
export HF_HUB_OFFLINE=1
run() {
  name=$1; shift
  for i in 1 2 3 4 5; do
    uv run python -u src/whisper_lora.py --name $name "$@" >> models/$name.log 2>&1 && break
    echo "attempt $i failed: $(date)" >> models/$name.log; sleep 30
  done
  (cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace 03_results.ipynb) >> models/final_eval.log 2>&1
}
run whisper-small
run whisper-small-lora --lora
