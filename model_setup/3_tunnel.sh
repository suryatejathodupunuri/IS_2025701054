#!/usr/bin/env bash
# [LAPTOP] Command 3: forward the GPU servers' ports to this laptop. Keep it open.
#   bash model_setup/3_tunnel.sh
set -euo pipefail
cd "$(dirname "$0")"
source ./cluster.env

FWD=()
for ((i = 0; i < NGPU; i++)); do
  p=$((PORT0 + i))
  FWD+=(-L "127.0.0.1:$p:127.0.0.1:$p")
done
echo "forwarding ports $PORT0..$((PORT0 + NGPU - 1)) from $NODE (leave this terminal open; Ctrl+C to close)"
exec ssh -N -o ServerAliveInterval=60 -o ExitOnForwardFailure=yes "${FWD[@]}" \
  -J "$GPU_USER@$GATEWAY" "$GPU_USER@$NODE"
