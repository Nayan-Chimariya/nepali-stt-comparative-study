#!/bin/zsh
# Final v2 on all clean data with the S5 recipe, then full fine-tuning against LoRA on the same 15 h (F2).
# With 85 h an epoch has four times the updates of the 20 h tests, so augmentation and joining start earlier.
cd "${0:A:h}/.."
run() {
  name=$1; shift
  for i in 1 2 3 4 5; do
    uv run python -u src/train.py --name $name "$@" >> models/$name.log 2>&1 && break
    echo "attempt $i failed: $(date)" >> models/$name.log; sleep 30
  done
  uv run python src/evaluate.py $name >> models/final_eval.log 2>&1
  (cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace 03_results.ipynb) >> models/final_eval.log 2>&1
}
run v2 --model v2 --epochs 50 --augment --augment-from 2 --join 15 --join-from 5
F2=(--hours 15 --epochs 8 --batch-seconds 32 --accum 2 --augment --join 15)
run f2-full --model ft --lr 1e-4 $F2
run f2-lora --model ft-lora --lr 5e-4 $F2
