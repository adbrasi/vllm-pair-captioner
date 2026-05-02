#!/usr/bin/env bash
# Sobe vLLM servindo o modelo Qwen3-VL (ou similar com vision + reasoning) em
# OpenAI-compatible endpoint na porta 8016. Otimizado pra rodar localmente em
# 1 GPU com VRAM suficiente (ver tabela de VRAM no README).
#
# Uso:
#   MODEL=/caminho/do/modelo ./serve_vllm.sh
#
# Defaults assumem RTX 5090 32GB com NVFP4 (~22GB do modelo). Pra GPU maior,
# pode subir MAX_MODEL_LEN/MAX_NUM_SEQS/MAX_BATCHED_TOKENS.

set -euo pipefail

MODEL="${MODEL:-/workspace/models/qwen36-nvfp4}"
PORT="${PORT:-8016}"
SERVED_NAME="${SERVED_NAME:-qwen-local}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-4096}"
GPU_UTIL="${GPU_UTIL:-0.94}"
KV_DTYPE="${KV_DTYPE:-fp8}"
LOG="${LOG:-vllm.log}"

# longest_edge=1280 shortest_edge=280: limita tokens visuais por imagem
# (~900 tokens em 1280x720 com Qwen3-VL @ 32x32 patches). Sem isso, imagens
# 1080p+ explodem o orçamento de contexto e dão erro de truncation.
MM_KWARGS='{"images_kwargs": {"size": {"longest_edge": 1280, "shortest_edge": 280}}}'

if [ ! -d "$MODEL" ]; then
    echo "ERRO: modelo não encontrado em $MODEL"
    echo "baixe primeiro com: python download_model.py"
    exit 1
fi

echo "==> serving $MODEL on :$PORT (served-model-name=$SERVED_NAME)"
echo "    max-model-len=$MAX_MODEL_LEN num-seqs=$MAX_NUM_SEQS batched-tokens=$MAX_BATCHED_TOKENS"
echo "    kv-cache=$KV_DTYPE gpu-util=$GPU_UTIL"

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
exec vllm serve "$MODEL" \
    --port "$PORT" \
    --served-model-name "$SERVED_NAME" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --reasoning-parser qwen3 \
    --kv-cache-dtype "$KV_DTYPE" \
    --enable-prefix-caching \
    --gpu-memory-utilization "$GPU_UTIL" \
    --mm-processor-kwargs "$MM_KWARGS" \
    2>&1 | tee "$LOG"
