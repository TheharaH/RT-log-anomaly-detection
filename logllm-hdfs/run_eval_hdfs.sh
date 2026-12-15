#!/bin/bash
# Launch LogLLM HDFS evaluation: one shard per GPU, then merge.
cd "$(dirname "$0")"
N=${NUM_SHARDS:-4}
mkdir -p logs
for i in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=$i .venv/bin/python eval_sharded.py run --shard $i --num_shards $N > logs/eval_shard$i.log 2>&1 &
done
wait
.venv/bin/python eval_sharded.py merge --num_shards $N 2>&1 | tee logs/eval_final.log
