#!/bin/zsh
# Repeat the 85 h fine-tuning with the settings of `ft`. That run skipped 7,154 batches in epochs 1 to 4 (out of memory).
# Batches that do not fit are now split and retried. The old model stays in models/ft for comparison.
cd "${0:A:h}/.."
name=ft-clean
for i in 1 2 3 4 5; do
  uv run python -u src/train.py --name $name --model ft --epochs 6 --lr 1e-4 --batch-seconds 32 --accum 2 --augment --join 15 >> models/$name.log 2>&1 && break
  echo "attempt $i failed: $(date)" >> models/$name.log; sleep 30
done
uv run python src/evaluate.py $name >> models/final_eval.log 2>&1
(cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace 03_results.ipynb) >> models/final_eval.log 2>&1
