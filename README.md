# vllm-pair-captioner

Pipeline para gerar **captions transformacionais** (estilo "Shift the camera to...", "Change the scene to...") em **pares de imagens consecutivas** (`<key>_A.jpg` + `<key>_B.jpg`) usando um modelo Qwen3-VL servido localmente via vLLM. Pensado para datasets de **image-to-image continuation / video diffusion**.

Cada par no dataset tem 4 arquivos:

```
<key>_A.jpg   imagem de referência (frame anterior)
<key>_A.txt   booru tags da imagem A (não tocada)
<key>_B.jpg   imagem alvo (frame seguinte)
<key>_B.txt   <— sobrescrito pelo short_prompt do modelo
```

O modelo recebe ambas as imagens + ambas as listas de booru tags, e devolve um JSON `{"detailed_analysis": "...", "short_prompt": "..."}`. O script salva apenas o `short_prompt` em `_B.txt`.

---

## Hardware

| GPU | Modelo recomendado | Setup |
|---|---|---|
| **RTX 5090 32GB / RTX PRO 4500 32GB** | `sakamakismile/Huihui-Qwen3.6-35B-A3B-abliterated-NVFP4` (22GB) | Quantizado NVFP4. Cabe com folga. |
| **RTX 6000 Ada 48GB / L40S 48GB** | NVFP4 (folga grande) ou Qwen3-VL-32B FP8 | KV cache farto, max-model-len pode subir |
| **A100 80GB / H100 80GB / RTX PRO 6000 96GB** | `huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated` (BF16, 67GB) | Full precision. **Melhor aderência ao system prompt** (testado 100% transformacional vs 20% no NVFP4). |
| **2× A100 / 2× H100** | Qwen3-VL-72B BF16 com tensor-parallel-size=2 | Top tier. |

Requisitos comuns: CUDA 12.x+ no host, ~250GB de disco (modelo + dataset + caches), 64GB RAM.

---

## Quickstart

```bash
git clone https://github.com/<seu-user>/vllm-pair-captioner.git
cd vllm-pair-captioner

# 1. venv + cliente
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. vLLM (NIGHTLY pra Blackwell sm_120; estável basta pra Hopper/Ampere)
.venv/bin/pip install --pre vllm \
    --extra-index-url https://wheels.vllm.ai/nightly \
    --extra-index-url https://download.pytorch.org/whl/nightly/cu130
# (em GPU mais antiga, tente: pip install vllm)

# 3. baixar modelo
export HF_TOKEN=hf_xxx
.venv/bin/python download_model.py sakamakismile/Huihui-Qwen3.6-35B-A3B-abliterated-NVFP4 ./models/qwen-vlm
# pra full BF16:
# .venv/bin/python download_model.py huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated ./models/qwen-bf16

# 4. servir vLLM em janela 1
MODEL=./models/qwen-vlm bash serve_vllm.sh
# espere "Application startup complete" — pode levar 5-15min na 1ª vez (compile)

# 5. rodar batch em janela 2 (a configuração `qwen-local` aponta pra 127.0.0.1:8016)
.venv/bin/python batch_caption.py /caminho/do/dataset --backend qwen-local --concurrency 24
```

---

## Configurando o backend

Em `batch_caption.py`, edite `BACKENDS["qwen-local"]` se você mudou porta ou served-model-name:

```python
"qwen-local": {
    "base_url": "http://127.0.0.1:8016/v1",
    "model": "qwen-local",   # = --served-model-name no serve_vllm.sh
    "supports_thinking": True,
},
```

Se for usar um endpoint Modal/remoto, edite o backend `qwen` ou crie um novo.

---

## Sintaxe do dataset

Os pares são auto-detectados em qualquer pasta:

```
dataset/
  ABCDE_image_0001_A.jpg
  ABCDE_image_0001_A.txt    # booru tags
  ABCDE_image_0001_B.jpg
  ABCDE_image_0001_B.txt    # booru tags (será sobrescrito)
  ABCDE_image_0002_A.jpg
  ...
```

Suffixos `_A` e `_B` são obrigatórios. As `.txt` carregam booru tags (uma única linha, separadas por vírgula); o script faz **snapshot imutável** dessas tags em `.booru-cache.json` antes de qualquer escrita, então nunca se perdem mesmo se reprocessar várias vezes com backends diferentes.

---

## Idempotência / resume

- `.processed-<backend>.jsonl` registra cada par concluído. Re-rodar pula automaticamente.
- `--overwrite` força re-processar tudo.
- Mudar de backend (`qwen-local` → `qwen`) cria um log NOVO, então re-processa do zero (intencional, pra você comparar saídas).

Para mesclar logs de backends diferentes (skip cumulativo):

```bash
python -c "
import json
from pathlib import Path
ds = Path('/path/to/dataset')
seen = {}
for p in [ds/'.processed-qwen.jsonl', ds/'.processed-qwen-local.jsonl']:
    if not p.exists(): continue
    for line in p.read_text().splitlines():
        if line.strip():
            try: seen.setdefault(json.loads(line)['key'], json.loads(line))
            except: pass
with (ds/'.processed-qwen.jsonl').open('w') as f:
    for k,e in seen.items(): f.write(json.dumps(e)+'\n')
print('merged', len(seen))
"
```

---

## Status JSON

`dump_status.py` regenera `caption_status.json` com listas explícitas de processados/pendentes:

```bash
python dump_status.py /path/to/dataset
# total=10063 processed=10063 pending=0
```

---

## Throughput observado

| Modelo | GPU | Concurrency | Pares/s | Notas |
|---|---|---|---|---|
| Qwen3.6-35B NVFP4 | RTX 5090 32GB | 24 | ~0.86 | thinking ON, GPU 99% |
| Qwen3.6-35B NVFP4 | RTX 5090 32GB | 32 | ~0.7 | já satura, perde |
| Qwen3.6-35B BF16 (Modal endpoint) | full precision | 128 client | ~1.55 | autoscale 4-8 GPUs |

Cold start primeira inicialização: **5-15min** (`torch.compile` + cudagraph capture + flashinfer kernel build pra arch nova). Próximas: **~3min** (cache hit). Caches em:

- `~/.cache/vllm/torch_compile_cache/`
- `~/.cache/flashinfer/`

**Não delete esses caches** entre runs.

---

## Pitfalls que cobramos cara pra descobrir

### 1. Imagens grandes estouram contexto
Qwen3-VL **default** pode tokenizar 1920x1080 em ~2040 visual tokens. 2 imagens = 4080 tokens; com system prompt de 2.5k + thinking de até 6k, **estoura `max-model-len`** e dá erro `Mismatch in image token count`.

**Fix (já aplicado em `serve_vllm.sh`)**: passa `--mm-processor-kwargs '{"images_kwargs": {"size": {"longest_edge": 1280, "shortest_edge": 280}}}'`. Cada imagem 1280x720 = ~900 tokens, total ~1800 — cabe em `max-model-len 16384` com folga pra thinking.

Cliente também faz **downscale 1024px** antes de enviar (ver `CAPTION_IMG_MAX_SIDE`), economizando bandwidth.

### 2. Mamba block_size > max_num_batched_tokens
Qwen3.6 tem partes Mamba híbridas. vLLM auto-define `block_size=2096`. Se `max-num-batched-tokens` < 2096, dá `AssertionError: In Mamba cache align mode...`.

**Fix**: `--max-num-batched-tokens 4096` (já no `serve_vllm.sh`).

### 3. OOM no startup
Modelo + cudagraphs + KV cache podem espremer os últimos GBs. Sintoma: `Free memory on device cuda:0 (2.14/31.36 GiB) on startup is less than desired GPU memory utilization (0.94)`.

**Fix**:
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (já no script)
- baixar `--gpu-memory-utilization` pra 0.90
- baixar `--max-num-seqs` pra 16

### 4. NVFP4 + sm_120 (Blackwell) demora pra compilar
Primeira vez compila kernels CUTLASS pra sua arch — pode levar **10-15 min**. Sintomas no log: muitos processos `nvcc/cicc/ptxas` ativos. Não é travamento.

### 5. Modelo quantizado (NVFP4) tem aderência menor ao system prompt
NVFP4 W4A4 perde precisão. No nosso teste, o modelo quantizado gerava captions **absolutos** ("A medium shot of a girl...") em ~80% dos casos, em vez de **transformacionais** ("Shift the camera to...") como o system prompt manda.

**Trade-off**:
- NVFP4 cabe em 32GB e é rápido (0.86 par/s), mas precisa de prompt extra-firme ou pós-processamento
- BF16 full em GPU 80GB+ entrega 100% transformacional out-of-the-box

### 6. Thinking gera mas não vem em `reasoning_content`
Com `--reasoning-parser qwen3` + `response_format=json_object`, o thinking é gerado (paga em `completion_tokens`) mas o vLLM não devolve no campo `reasoning_content` separado. O conteúdo final (JSON) tá certo. Não é bug crítico, só mais difícil de debugar.

### 7. `'NoneType' object has no attribute 'strip'`
Modelo às vezes retorna response com `content=None`. O script faz 3 retries com backoff exponencial; quase sempre o 2º ou 3º funciona. Visto em ~0.1% dos pares.

---

## Customizando o system prompt

`system_prompt.txt` é lido a cada execução (não hardcoded). Edite à vontade. Se quiser **forçar** estilo transformacional num modelo quantizado:

```
6. MANDATORY TRANSFORMATIONAL PHRASING:
The "short_prompt" MUST start with one of these patterns:
- "Shift to..." / "Shift the camera to..."
- "Change to..." / "Change the scene to..."
- "In the same background, ..." / "In the same setting, ..."
- "Continue the scene with..."
NEVER start with absolute descriptors like "A medium shot of..." or "Two girls...".
```

E baixe a temperatura no script (em `caption_one`, `temperature=0.4` → `0.1`).

---

## Salvando o dataset processado

Inclusos:
- `zip_dataset.py` — chunka o dataset em zips de até 4.5GB (limite HF Hub)
- `upload_hf.py` — sobe os zips pra repo HF dataset (XET turbo)

```bash
python zip_dataset.py /path/to/dataset
# gera dataset_zips/recortados_000.zip, recortados_001.zip, ...

# ajuste REPO_ID e PUBLIC=True/False em upload_hf.py
HF_TOKEN=hf_xxx python upload_hf.py
```

---

## Licença

Código aberto / use à vontade. O modelo e os dados são de responsabilidade de quem usa.
