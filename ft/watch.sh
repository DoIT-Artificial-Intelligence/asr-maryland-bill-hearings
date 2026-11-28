#!/usr/bin/env bash
# Local watcher: restart the spot VM after preemption; when eval is done, pull results and stop the VM.
V=stt-ft-8xh100; Z=us-east4-a
while true; do
  s=$(gcloud compute instances describe $V --zone=$Z --format="value(status)")
  if [ "$s" = TERMINATED ]; then echo "$(date -u +%T) preempted -> starting"; gcloud compute instances start $V --zone=$Z >/dev/null 2>&1 || echo "start failed (no capacity?), retrying"; fi
  if [ "$s" = RUNNING ]; then
    m=$(timeout 60 gcloud compute ssh $V --zone=$Z --command="ls ~/EVAL_DONE 2>/dev/null; tail -n 1 ~/run_v2/logs/version_0/metrics.csv 2>/dev/null; grep -c Traceback ~/train.log" 2>/dev/null)
    echo "$(date -u +%T) $(echo $m | tr '\n' ' ')"
    if echo "$m" | grep -q EVAL_DONE; then
      timeout 300 gcloud compute scp --zone=$Z $V:~/parakeet-tdt-0.6b-v2-mdft.jsonl results/hyp/ && \
      timeout 300 gcloud compute scp --zone=$Z --recurse $V:~/run_v2/logs results/ft_logs && \
      timeout 900 gcloud compute scp --zone=$Z $V:~/run_v2/final.nemo results/parakeet-tdt-0.6b-v2-mdft.nemo && \
      gcloud compute instances stop $V --zone=$Z --discard-local-ssd=true && echo WATCH_DONE && exit 0
    fi
  fi
  sleep 120
done
