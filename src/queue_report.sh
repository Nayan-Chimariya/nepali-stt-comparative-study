#!/bin/zsh
# Score v1 and the fine-tuned model once both are done, then save the results notebook with its outputs.
cd "${0:A:h}/.."
book() { (cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace 03_results.ipynb); }
while pgrep -f "queue_night.sh" >/dev/null; do sleep 20; done
for m in v1 ft; do uv run python src/evaluate.py $m; done
book
while pgrep -f "queue_screen.sh" >/dev/null; do sleep 60; done
book
