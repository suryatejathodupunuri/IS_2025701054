# Model setup: serving the models on 3 × GTX 1080 Ti

This folder serves the two models with `llama.cpp` on a GPU node with **3 × NVIDIA GTX 1080 Ti (11 GB, Pascal, compute capability 6.1)**. The experiments then run from a laptop through an SSH tunnel.

## Why llama.cpp

Pascal GPUs (sm_61) are not supported by vLLM, which needs sm_70 or newer, and they have very slow fp16. A quantised `llama.cpp` server is therefore the practical choice:

- Weights are 4-bit GGUF (`Q4_K_M`) from Hugging Face. Each model fits on one 11 GB card.
- One `llama-server` runs per GPU, each with the full model.
- Each server has 2 parallel slots of 16k tokens (`-c 32768 -np 2`), flash attention and an 8-bit KV cache.
- Requests are spread round-robin over the 3 servers, on ports 8080, 8081 and 8082.
- Reasoning is switched per request through the chat template (`--jinja --reasoning-format deepseek`).

| Model | Hugging Face repo | File |
|---|---|---|
| Qwen3.5-9B | `unsloth/Qwen3.5-9B-GGUF` | `Qwen3.5-9B-Q4_K_M.gguf` |
| Gemma 4 12B | `unsloth/gemma-4-12b-it-GGUF` | `gemma-4-12b-it-Q4_K_M.gguf` |

## Files

| File | Where it runs | What it does |
|---|---|---|
| `cluster.env` | – | Settings for all scripts: account, gateway, node, ports, models, CUDA/CMake modules |
| `1_send.sh` | laptop | Copies this folder (scripts + llama.cpp source) to `/scratch/$USER/model_setup` on the node |
| `2_gpu_serve.sh 1\|2` | GPU node | First run builds llama.cpp for sm_61 (about 10–15 min) and downloads the model. Then starts one server per GPU |
| `3_tunnel.sh` | laptop | Forwards ports 8080–8082 from the node to the laptop |
| `llama.cpp/` | – | llama.cpp source, version in `llama.cpp/VERSION_TAG` |

## Steps

0. **Get the source and configure.** The llama.cpp source is not stored in git, so clone it first. Then edit `model_setup/cluster.env` and set your own account (`GPU_USER`), gateway and node:
   ```bash
   git clone https://github.com/ggml-org/llama.cpp model_setup/llama.cpp   # we used version v1.1.1
   ```
   If your cluster has no environment modules, set `CUDA_MODULE` and `CMAKE_MODULE` to modules that exist, or remove the `module load` line. You need CUDA 12.x (≤ 12.8 for driver 570) and CMake ≥ 3.24.
1. **Laptop:** `bash model_setup/1_send.sh`
2. **GPU node,** inside `tmux` so the servers survive a disconnect:
   ```bash
   cd /scratch/$USER/model_setup && tmux new -s llm
   bash 2_gpu_serve.sh 1        # model 1 (Qwen3.5-9B); wait for READY
   ```
3. **Laptop, second terminal:** `bash model_setup/3_tunnel.sh` (leave it open)
4. **Laptop:** `bash run_all.sh --model1 qwen3.5-9b`
5. **Switch to model 2:**
   - On the node: Ctrl+C, then `bash 2_gpu_serve.sh 2`.
   - On the laptop: `bash run_all.sh --model2 gemma4-12b`. This translates with Gemma, back-translates every output for chrF++, and evaluates.

## Troubleshooting

- **`port ... already in use`:** another server is still running on the node. Stop it, or change `PORT0`.
- **Server dies while loading:** check `logs/server_gpu<i>.log`. Out-of-memory errors usually mean another process is using the GPU (check `nvidia-smi`).
- **Build fails:** see `logs/build.log`. Make sure `CMAKE_CUDA_ARCHITECTURES=61` matches your GPUs; use 75 for RTX 20xx and 86 for RTX 30xx.
- **Different number of GPUs:** set `NGPU`, and pass matching `--urls` to `run_all.sh`.
- **Slow throughput:** expect about 40–60 s per table without reasoning and about 5–6 min with reasoning on these cards.
