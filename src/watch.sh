#!/bin/zsh
# Exit at the first new crash, finished epoch, stalled log or finished queue, so whoever started this gets told.
cd "${0:A:h}/.."
bad='Traceback|[A-Za-z]*Error[: ]|attempt [0-9]+ failed|Killed'
n0=$(cat models/*.log(N) | grep -cE "$bad"); e0=$(cat models/*.log(N) | grep -c '^epoch ')
while pgrep -f 'src/queue_(night|screen|screen2|report|final|whisper|rerun|medium).sh' >/dev/null; do
  sleep 20
  if [ $(cat models/*.log | grep -cE "$bad") -gt $n0 ]; then echo "CRASH $(date)"; grep -hE "$bad" $(ls -t models/*.log | head -1) | tail -3 | cut -c1-250; exit; fi
  if [ "$1" = epochs ] && [ $(cat models/*.log | grep -c '^epoch ') -gt $e0 ]; then echo "EPOCH DONE"; grep -h '^epoch ' $(ls -t models/*.log | head -1) | tail -1; exit; fi
  if [ -z "$(/usr/bin/find models reports -mmin -15 -type f | head -1)" ]; then echo "STALLED: no file written for 15 minutes $(date)"; exit; fi
done
echo "ALL QUEUES FINISHED $(date)"
