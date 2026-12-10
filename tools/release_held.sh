#!/bin/bash
# Runs on the Mac. Releases this project's held SLURM jobs a few at a time, so that jobs from other projects of the
# same user still get GPUs under the 4-GPU cap:   tools/release_held.sh "wrapup pick"
# Job names listed first are released first.
# At most 2 of our jobs are active while any other job of the user is queued or running, otherwise 4.
# Submit jobs held (sbatch --hold) or hold them (scontrol hold). Exits when nothing is held, or if ssh fails.
NAMES=${1:-"wrapup pick"}
IGNORE=${2:-"cpu_python repair_labels setup_depth"}     # our own CPU-only jobs: neither counted as ours nor as someone else's
while true; do
  OUT=$(ssh -o BatchMode=yes -o ConnectTimeout=15 kempner 'squeue -u $USER -h -o "%i %j %T %r"') || { echo "ssh failed, stopping"; exit 1; }
  HELD=(); ACTIVE=0; OTHER=0
  while read -r ID NAME STATE REASON; do
    [ -z "$ID" ] && continue
    if [[ " $NAMES " == *" $NAME "* ]]; then
      if [ "$REASON" = JobHeldUser ]; then HELD+=("$ID"); else ACTIVE=$((ACTIVE + 1)); fi
    elif [[ " $IGNORE " != *" $NAME "* ]]; then OTHER=$((OTHER + 1)); fi
  done <<< "$OUT"
  [ ${#HELD[@]} -eq 0 ] && { echo "$(date +%H:%M) nothing held, done"; exit 0; }
  CAP=4; [ $OTHER -gt 0 ] && CAP=2
  N=$((CAP - ACTIVE))
  if [ $N -gt 0 ]; then
    # release order: job names in the order given on the command line, then by job id
    IDS=$(for NM in $NAMES; do awk -v n="$NM" '$2 == n && $4 == "JobHeldUser" {print $1}' <<< "$OUT" | sort -n; done | head -$N | paste -sd, -)
    ssh -o BatchMode=yes -o ConnectTimeout=15 kempner "scontrol release $IDS" || { echo "ssh failed, stopping"; exit 1; }
    echo "$(date +%H:%M) released $IDS (active $ACTIVE, other $OTHER, held ${#HELD[@]})"
  fi
  sleep 60
done
