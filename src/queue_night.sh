#!/bin/zsh
# Wait for v1, finish it if it was interrupted, then fine-tune. Each command resumes from its last epoch.
cd "${0:A:h}/.."
while pgrep -f "python.* src/train.py --name v1 " >/dev/null; do sleep 20; done
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "attempt $i failed: $(date)"; sleep 30; done; return 1; }
retry uv run python -u src/train.py --name v1 --model v1 --epochs 15 >> models/v1.log 2>&1
echo "fine-tuning started $(date)" >> models/ft.log
retry uv run python -u src/train.py --name ft --model ft --epochs 6 --lr 1e-4 --batch-seconds 32 --accum 2 --augment --join 15 >> models/ft.log 2>&1
echo "queue finished $(date), status $?" >> models/ft.log
