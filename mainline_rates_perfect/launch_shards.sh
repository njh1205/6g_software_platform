#!/bin/bash
# Launch sharded perfect-CSI SVD/GMD/UCD main-line runs.
# 100 channels per config, split into NSHARD shards x CH_PER channels.
# Shard s uses seed 20260706 + s*100000 (independent channel realizations).
# The SAME seed set is used for d=4 and d=3 so both configs share identical
# channel realizations (paired comparison); only the stream count differs.
set -u
BASE=/work/mainline/rates_perfect
NSHARD=20
CH_PER=5
mkdir -p "$BASE/logs"
: > "$BASE/logs/pids.txt"
for d in 4 3; do
  for s in $(seq 0 $((NSHARD-1))); do
    seed=$((20260706 + s*100000))
    tag=$(printf "%02d" "$s")
    outdir="$BASE/d$d/shard_$tag"
    log="$BASE/logs/d${d}_shard${tag}.log"
    mkdir -p "$outdir"
    cd /work/wcl || exit 1
    OMP_NUM_THREADS=4 TF_CPP_MIN_LOG_LEVEL=3 nohup bash /work/mainline/_ts_run.sh "$log" \
      python3 -u classical/compare_hybrid_svd_gmd_ucd.py \
      --num-users 8 --num-tx-antennas 128 --num-rx-antennas 4 --num-rf-chains 32 \
      --num-streams-per-user "$d" --bits-per-symbol 6 --channel-type cdl-a --mode perfect \
      --snr-start-db 5 --snr-stop-db 35 --snr-step-db 2.5 \
      --num-channels "$CH_PER" --train-num-samples 256 --train-num-repeats 2 \
      --covariance-num-samples 512 --seed "$seed" --out-dir "$outdir" >/dev/null 2>&1 &
    echo "$! d$d shard_$tag seed=$seed" >> "$BASE/logs/pids.txt"
    sleep 0.25
  done
done
echo "LAUNCHED $(wc -l < "$BASE/logs/pids.txt") shards"
