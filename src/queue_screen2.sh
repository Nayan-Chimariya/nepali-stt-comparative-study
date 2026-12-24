#!/bin/zsh
# Follow-up tests. S2: joined clips from the first epoch learned slowly and hurt short clips.
# S3: with augmentation from the first step the Conformer never learned (loss stuck at 3.1), so it now starts at epoch 3.
cd "${0:A:h}/.."
while pgrep -f "queue_screen.sh" >/dev/null; do sleep 20; done
run() {
  name=$1; shift
  for i in 1 2 3; do
    uv run python -u src/train.py --name $name --hours 20 --epochs 20 "$@" >> models/$name.log 2>&1 && break
    echo "attempt $i failed: $(date)" >> models/$name.log; sleep 30
  done
  uv run python src/evaluate.py $name --sets fleursdev >> models/screen_eval.log 2>&1
}
run s4-conformer-short --model v2 --augment --augment-from 3
run s5-short-then-join --model v2 --augment --augment-from 3 --join 15 --join-from 9
