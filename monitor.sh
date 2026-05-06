#!/bin/bash
# 每10条自动分析，出错即停；含内存防护
set -e

RESULT_FILE="results/baseline/bfcl_results/Qwen3-30B-A3B-baseline/multi_turn/BFCL_v4_multi_turn_long_context_result.json"
LOG_FILE="run_resume_latest.log"
CHECKPOINT_INTERVAL=4
TARGET=200
MEM_FREE_THRESHOLD_GB=50  # 主内存低于此值时触发 drop_caches

# 内存防护：每次 checkpoint 或需要时调用
memory_guard() {
    # 1) 释放页面缓存
    echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
    # 2) 全局 swappiness 极低 + cgroup 级别禁止 swap
    echo 1 > /proc/sys/vm/swappiness 2>/dev/null || true
    echo 0 > /sys/fs/cgroup/memory/memory.swappiness 2>/dev/null || true
    
    local mem_free_kb=$(awk '/MemFree/{print $2}' /proc/meminfo)
    local mem_free_gb=$((mem_free_kb / 1048576))
    local cgroup_swap_bytes=$(($(cat /sys/fs/cgroup/memory/memory.memsw.usage_in_bytes 2>/dev/null || echo 0) - $(cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null || echo 0)))
    local cgroup_swap_mb=$((cgroup_swap_bytes / 1048576))
    
    echo "[Monitor] Memory: ${mem_free_gb}Gi free | Cgroup swap: ${cgroup_swap_mb}MB | cgroup.swappiness=$(cat /sys/fs/cgroup/memory/memory.swappiness 2>/dev/null)"
    
    if [ "$mem_free_gb" -lt "$MEM_FREE_THRESHOLD_GB" ]; then
        echo "[Monitor] WARNING: Free memory ${mem_free_gb}Gi < ${MEM_FREE_THRESHOLD_GB}Gi threshold!"
        return 1
    fi
    # 如果本 cgroup 的 swap 超过 500MB，报警
    if [ "$cgroup_swap_mb" -gt 500 ]; then
        echo "[Monitor] WARNING: Cgroup swap usage ${cgroup_swap_mb}MB > 500MB!"
        return 1
    fi
    return 0
}

# vLLM 推理健康检查（不只是 /v1/models，要发真实请求）
vllm_health_check() {
    # 先检查 API 可达
    if ! curl -s -m 5 http://localhost:8005/v1/models >/dev/null 2>&1; then
        echo "[Monitor] vLLM API unreachable"
        return 1
    fi
    # 发真实推理请求
    local resp
    resp=$(curl -s -m 30 http://localhost:8005/v1/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"/root/share/models/Qwen3-30B-A3B","prompt":"Hi","max_tokens":3,"temperature":0.01}' 2>&1)
    if echo "$resp" | grep -q '"text"'; then
        echo "[Monitor] vLLM inference: OK"
        return 0
    else
        echo "[Monitor] vLLM inference FAILED: $resp"
        return 1
    fi
}

# CB worker 健康检查
cb_worker_check() {
    local cb_errs
    cb_errs=$(grep -c -E "mmap|Cannot allocate|OOM" /root/vllm/logs/worker_cb.log 2>/dev/null) || cb_errs=0
    if [ "$cb_errs" -gt 0 ]; then
        echo "[Monitor] CB worker has $cb_errs mmap/OOM errors!"
        return 1
    fi
    return 0
}

start_count=$(wc -l < "$RESULT_FILE")
echo "[Monitor] Starting from $start_count entries, target $TARGET"
next_checkpoint=$((start_count + CHECKPOINT_INTERVAL))

# 初始内存防护
echo "[Monitor] Initial memory guard..."
memory_guard

# 启动 run.py
cd /root/bfcl_compression_bench
nohup python -u run.py generate \
  --mode baseline \
  --test-category multi_turn_long_context \
  --compress-mode token_budget \
  --temperature 0.001 \
  --num-threads 1 \
  > "$LOG_FILE" 2>&1 &
RUN_PID=$!
echo "[Monitor] run.py started, PID=$RUN_PID"

check_results() {
    local from=$1
    local to=$2
    python3 -c "
import json, sys
with open('$RESULT_FILE') as f:
    lines = f.readlines()
conn_errors = []
overflow = []
good = 0
for i in range($from, min($to, len(lines))):
    d = json.loads(lines[i])
    tid = d.get('id','')
    r = d.get('result','')
    if isinstance(r, str) and 'Connection' in r:
        conn_errors.append(tid)
    elif isinstance(r, str) and 'maximum context length' in r:
        overflow.append(tid)
    elif isinstance(r, str) and 'Error' in r:
        conn_errors.append(f'{tid}: {r[:60]}')
    else:
        good += 1
print(f'Checked entries {$from}-{min($to,len(lines))-1}: good={good}, overflow={len(overflow)}, conn_err={len(conn_errors)}')
if conn_errors:
    print(f'CONNECTION ERRORS: {conn_errors}')
    sys.exit(1)
if overflow:
    print(f'  (overflow IDs: {overflow})')
sys.exit(0)
"
}

while true; do
    sleep 15
    # 检查进程是否还活着
    if ! kill -0 $RUN_PID 2>/dev/null; then
        count=$(wc -l < "$RESULT_FILE")
        echo "[Monitor] run.py exited. Entries: $count"
        if [ "$count" -ge "$TARGET" ]; then
            echo "[Monitor] ALL DONE! $count/$TARGET"
        else
            echo "[Monitor] PREMATURE EXIT at $count/$TARGET"
            echo "[Monitor] Last log lines:"
            tail -10 "$LOG_FILE"
        fi
        # Final check
        check_results $start_count $count
        exit 0
    fi

    count=$(wc -l < "$RESULT_FILE")
    
    if [ "$count" -ge "$next_checkpoint" ]; then
        echo ""
        echo "[Monitor] === Checkpoint at $count entries ($(date '+%H:%M:%S')) ==="
        
        # === 内存防护 ===
        echo "[Monitor] Running memory guard..."
        if ! memory_guard; then
            echo "[Monitor] ALERT: Memory critically low! Killing run.py"
            kill $RUN_PID 2>/dev/null
            echo "[Monitor] Stopped at $count entries"
            exit 5
        fi

        # === vLLM 推理健康检查 ===
        if ! vllm_health_check; then
            echo "[Monitor] ALERT: vLLM unhealthy! Killing run.py"
            kill $RUN_PID 2>/dev/null
            echo "[Monitor] Stopped at $count entries"
            exit 2
        fi
        
        # === CB worker 健康检查 ===
        if ! cb_worker_check; then
            echo "[Monitor] ALERT: CB worker has OOM errors! Killing run.py"
            kill $RUN_PID 2>/dev/null
            echo "[Monitor] Stopped at $count entries"
            exit 6
        fi
        
        # === 检查日志中的连接错误 ===
        conn_errs=$(grep -c "Connection refused\|Connection error\|ConnectionError" "$LOG_FILE" 2>/dev/null || true)
        if [ "$conn_errs" -gt 0 ]; then
            echo "[Monitor] ALERT: $conn_errs connection errors in log! Killing run.py"
            kill $RUN_PID 2>/dev/null
            echo "[Monitor] Stopped at $count entries"
            exit 3
        fi
        
        # === 分析这批结果 ===
        check_from=$((next_checkpoint - CHECKPOINT_INTERVAL))
        if ! check_results $check_from $count; then
            echo "[Monitor] ALERT: Bad results found! Killing run.py"
            kill $RUN_PID 2>/dev/null
            echo "[Monitor] Stopped at $count entries"
            exit 4
        fi
        
        echo "[Monitor] ALL CHECKS PASSED | Next checkpoint: $((next_checkpoint + CHECKPOINT_INTERVAL))"
        next_checkpoint=$((next_checkpoint + CHECKPOINT_INTERVAL))
    fi
done
