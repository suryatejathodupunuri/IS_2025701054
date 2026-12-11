#!/usr/bin/env bash
# [LAPTOP] Step 1: copy this model_setup folder (scripts + llama.cpp source) to the GPU node.
#   bash model_setup/1_send.sh
# Asks for your password twice: once for the gateway, once for the node.
set -euo pipefail
cd "$(dirname "$0")"
source ./cluster.env

rsync -avh --progress --exclude /logs \
  -e "ssh -J $GPU_USER@$GATEWAY" \
  ./ "$GPU_USER@$NODE:/scratch/$GPU_USER/model_setup/"

echo
echo "Sent. On the GPU node:  cd /scratch/$GPU_USER/model_setup && tmux new -s llm,  then  bash 2_gpu_serve.sh 1"
