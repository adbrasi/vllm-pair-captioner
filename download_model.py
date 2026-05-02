"""Baixa modelo HF pra disco local, com hf_xet (rápido).

Uso:
    HF_TOKEN=hf_xxx python download_model.py [REPO_ID] [DEST_DIR]

Exemplos:
    # NVFP4 (cabe em 32GB)
    python download_model.py sakamakismile/Huihui-Qwen3.6-35B-A3B-abliterated-NVFP4 ./models/qwen36-nvfp4

    # full BF16 (~67GB, precisa GPU 80GB+)
    python download_model.py huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated ./models/qwen36-bf16
"""
import os
import sys
from huggingface_hub import snapshot_download

DEFAULT_REPO = "sakamakismile/Huihui-Qwen3.6-35B-A3B-abliterated-NVFP4"
DEFAULT_DEST = "./models/qwen36-nvfp4"


def main() -> None:
    repo = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_REPO
    dest = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_DEST
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    print(f"==> downloading {repo} -> {dest}")
    path = snapshot_download(repo_id=repo, local_dir=dest, token=token)
    print(f"done: {path}")


if __name__ == "__main__":
    main()
