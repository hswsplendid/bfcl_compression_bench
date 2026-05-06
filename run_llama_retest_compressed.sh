#!/bin/bash
# Retest all 66 Llama-3.3-70B compressed samples that triggered compression
# Records full prompt messages (A/B/C segments)

set -e
cd /root/bfcl_compression_bench

# All 66 sample IDs that triggered compression
ALL_IDS=(8 16 24 25 33 51 52 53 55 57 59 61 62 63 68 70 72 73 75 80 81 82 84 86 87 88 90 92 93 94 95 99 102 109 110 112 113 118 120 122 123 125 127 128 130 131 132 133 134 136 141 142 148 153 162 165 166 167 169 174 179 184 186 190 191 196)

BATCH_SIZE=8
TOTAL=${#ALL_IDS[@]}
echo "Total samples: $TOTAL"

# Split into batches
for ((i=0; i<TOTAL; i+=BATCH_SIZE)); do
    batch=("${ALL_IDS[@]:i:BATCH_SIZE}")
    batch_num=$((i/BATCH_SIZE + 1))
    total_batches=$(( (TOTAL + BATCH_SIZE - 1) / BATCH_SIZE ))
    
    echo ""
    echo "=========================================="
    echo "  BATCH $batch_num / $total_batches: IDs ${batch[*]}"
    echo "=========================================="
    
    # Check health before each batch
    if ! curl -s http://localhost:6003/v1/models > /dev/null 2>&1; then
        echo "ERROR: Proxy not responding! Aborting."
        exit 1
    fi
    
    python3 run_llama_test.py --mode compressed --ids ${batch[*]} --batch-size $BATCH_SIZE 2>&1 | grep -E "COMPRESS|valid=|compression #|BATCH|ERROR|FAIL|PASS|Accuracy"
    
    echo "  Batch $batch_num done."
done

echo ""
echo "=========================================="
echo "  ALL BATCHES COMPLETE"
echo "=========================================="

# Verify completion
python3 -c "
import json, os
all_ids = [8, 16, 24, 25, 33, 51, 52, 53, 55, 57, 59, 61, 62, 63, 68, 70, 72, 73, 75, 80, 81, 82, 84, 86, 87, 88, 90, 92, 93, 94, 95, 99, 102, 109, 110, 112, 113, 118, 120, 122, 123, 125, 127, 128, 130, 131, 132, 133, 134, 136, 141, 142, 148, 153, 162, 165, 166, 167, 169, 174, 179, 184, 186, 190, 191, 196]
done_msgs = []
done_no_msgs = []
missing = []
for sid in all_ids:
    f = f'results/llama70b_compressed/prompt_logs/multi_turn_long_context_{sid}.jsonl'
    if os.path.exists(f):
        with open(f) as fh:
            first = json.loads(fh.readline())
            if 'messages' in first:
                done_msgs.append(sid)
            else:
                done_no_msgs.append(sid)
    else:
        missing.append(sid)
print(f'With full messages: {len(done_msgs)}/66')
print(f'Old format (no messages): {len(done_no_msgs)} -- {done_no_msgs}')
print(f'Missing log: {len(missing)} -- {missing}')
"
