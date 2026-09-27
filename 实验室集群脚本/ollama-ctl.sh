#!/bin/bash
BIN=~/ollama/dist/linux-amd64/ollama
LOG=~/ollama-gpu.log
PORT=11434
GPU=0

kill_this_instance() {
  pgrep -f "ollama serve" | while read pid; do
    if tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -q "OLLAMA_HOST=0.0.0.0:$PORT"; then
      pkill -9 -P $pid 2>/dev/null
      kill -9 $pid 2>/dev/null
      echo "killed ollama serve pid=$pid"
    fi
  done
  sweep_orphan_runners
}

# 只清理"父进程已退出"（PPID=1）的孤儿 llama-server。
# 不要用 `pkill -9 -f llama-server`：那是单实例时代的写法，在双实例部署下
# 会顺手杀掉另一个实例的 runner，导致对方在下一次请求时被迫重载模型。
sweep_orphan_runners() {
  for p in $(pgrep -f "llama-server" 2>/dev/null); do
    if [ "$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')" = "1" ]; then
      kill -9 "$p" 2>/dev/null && echo "killed orphan llama-server pid=$p"
    fi
  done
}

case "$1" in
  start)
    kill_this_instance
    sleep 3
    env CUDA_VISIBLE_DEVICES=$GPU \
        OLLAMA_HOST=0.0.0.0:$PORT \
        OLLAMA_CONTEXT_LENGTH=32768 \
        OLLAMA_NUM_PARALLEL=2 \
        OLLAMA_KEEP_ALIVE=-1 \
        OLLAMA_LOAD_TIMEOUT=30m \
        nohup $BIN serve > $LOG 2>&1 &
    sleep 6
    curl -s http://localhost:$PORT/api/tags > /dev/null && echo "OK: $PORT listening" || echo "FAIL: $PORT not listening"
    ;;
  stop)
    kill_this_instance
    echo "stopped"
    ;;
  status)
    curl -s http://localhost:$PORT/api/tags | head -c 100
    echo ""
    ;;
esac