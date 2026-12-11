#!/usr/bin/env bash
# [GPU NODE] Command 2: build llama.cpp (first time only), download the model from
# Hugging Face (first time only), start one server per GPU and stay running.
# Run inside tmux so it survives disconnects:
#   tmux new -s llm
#   bash 2_gpu_serve.sh 1      # serve model 1 (Qwen3.5-9B)
#   bash 2_gpu_serve.sh 2      # later: Ctrl+C, then serve model 2 (Gemma 4 12B)
set -euo pipefail
cd "$(dirname "$0")"
source ./cluster.env

case "${1:-}" in
  1) NAME=$MODEL1_NAME REPO=$MODEL1_REPO FILE=$MODEL1_FILE ;;
  2) NAME=$MODEL2_NAME REPO=$MODEL2_REPO FILE=$MODEL2_FILE ;;
  *) echo "usage: bash 2_gpu_serve.sh 1|2" >&2; exit 1 ;;
esac

S=/scratch/$USER
BUILD=$S/llama.cpp-build
SERVER=$BUILD/bin/llama-server
mkdir -p "$S/models" logs

# ---- load CUDA + cmake modules ----------------------------------------------
type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1 || true
module load "$CUDA_MODULE" "$CMAKE_MODULE"

# ---- 1. build llama.cpp for GTX 1080 Ti (sm_61), first time only --------------
if [[ ! -x $SERVER ]]; then
  echo "[1/3] building llama.cpp $(cat llama.cpp/VERSION_TAG) (about 10-15 min, only once) ..."
  cmake -S llama.cpp -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
        -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF > logs/build.log 2>&1 \
    || { tail -30 logs/build.log; echo "cmake configure failed, full log: logs/build.log" >&2; exit 1; }
  cmake --build "$BUILD" --target llama-server -j "$(nproc)" >> logs/build.log 2>&1 \
    || { tail -30 logs/build.log; echo "build failed, full log: logs/build.log" >&2; exit 1; }
fi
echo "[1/3] llama-server ready"

# ---- 2. download the model from Hugging Face, first time only (resumable) ---
GGUF=$S/models/$FILE
if [[ ! -f $GGUF.done ]]; then
  echo "[2/3] downloading $REPO/$FILE ..."
  curl -fL --retry 5 -C - -o "$GGUF" "https://huggingface.co/$REPO/resolve/main/$FILE"
  touch "$GGUF.done"
fi
echo "[2/3] model: $GGUF ($(du -h "$GGUF" | cut -f1))"

# ---- 3. one server per GPU ----------------------------------------------------
PIDS=()
cleanup() { echo "stopping servers ..."; kill "${PIDS[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

for ((i = 0; i < NGPU; i++)); do
  port=$((PORT0 + i))
  if (echo > /dev/tcp/127.0.0.1/$port) 2>/dev/null; then
    echo "port $port already in use on this node; stop that process or change PORT0 in cluster.env" >&2
    exit 1
  fi
  # 2 parallel requests per GPU, 16k tokens each (prompt + up to 12k thinking)
  CUDA_VISIBLE_DEVICES=$i "$SERVER" -m "$GGUF" --alias "$NAME" \
      --host 127.0.0.1 --port "$port" \
      -ngl 999 -c 32768 -np 2 -fa on -ctk q8_0 -ctv q8_0 \
      --jinja --reasoning-format deepseek --no-webui \
      > "logs/server_gpu$i.log" 2>&1 &
  PIDS+=($!)
done

for ((i = 0; i < NGPU; i++)); do
  port=$((PORT0 + i))
  echo -n "[3/3] loading on GPU $i "
  until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
    kill -0 "${PIDS[$i]}" 2>/dev/null \
      || { echo; tail -20 "logs/server_gpu$i.log"; echo "server on GPU $i died, log: logs/server_gpu$i.log" >&2; exit 1; }
    echo -n "."; sleep 3
  done
  echo " up on port $port"
done

echo
echo "============================================================"
echo " READY: $NAME on $NGPU GPUs, ports $PORT0..$((PORT0 + NGPU - 1))"
echo " Leave this running. Detach tmux with Ctrl+B then D."
echo " Laptop: bash model_setup/3_tunnel.sh (other terminal), then bash run_all.sh --model$1 $NAME"
echo "============================================================"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
wait
