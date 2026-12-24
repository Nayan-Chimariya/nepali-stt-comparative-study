#!/bin/zsh
# After the overnight queue: v1 to v2 steps on the same 20 h subset, adding one change at a time.
cd "${0:A:h}/.."
while pgrep -f "queue_night.sh" >/dev/null; do sleep 20; done
run() {
  name=$1; shift
  for i in 1 2 3; do
    uv run python -u src/train.py --name $name --hours 20 --epochs 20 "$@" >> models/$name.log 2>&1 && return 0
    echo "attempt $i failed: $(date)" >> models/$name.log; sleep 30
  done
}
run s0-base    --model v1
run s1-augment --model v1 --augment
run s2-join    --model v1 --augment --join 15
run s3-conformer --model v2 --augment --join 15
