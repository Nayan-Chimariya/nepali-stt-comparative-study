#!/bin/zsh
# Whisper-medium with LoRA on the Mac, when free Colab GPU time ran out. Same 15 h and settings as the Colab notebook:
# batch x accum is 16. Resumes from the last save.
cd "${0:A:h}/.."
export HF_HUB_OFFLINE=1
name=whisper-medium-lora
for i in 1 2 3 4 5; do
  uv run python -u src/whisper_lora.py --name $name --base openai/whisper-medium --lora --batch 2 --accum 8 --score-batch 8 >> models/$name.log 2>&1 && break
  echo "attempt $i failed: $(date)" >> models/$name.log; sleep 30
done
(cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace 03_results.ipynb) >> models/final_eval.log 2>&1
