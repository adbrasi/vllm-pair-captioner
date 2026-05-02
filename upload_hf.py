"""Upload zips pro HF Hub como dataset repo. Usa XET (rápido).

Uso:
    HF_TOKEN=hf_xxx python upload_hf.py <REPO_ID> [ZIP_DIR] [--private]

Exemplo:
    HF_TOKEN=hf_xxx python upload_hf.py myuser/meu-dataset ./dataset_zips
"""
import argparse
import os
import time
from pathlib import Path

from huggingface_hub import HfApi, create_repo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id", help="user/repo (será criado se não existir)")
    ap.add_argument("zip_dir", nargs="?", default="./dataset_zips")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        raise SystemExit("set HF_TOKEN")

    api = HfApi(token=token)
    print(f"==> creating repo {args.repo_id} (dataset, private={args.private})")
    create_repo(args.repo_id, token=token, repo_type="dataset",
                exist_ok=True, private=args.private)

    zips = sorted(Path(args.zip_dir).glob("*.zip"))
    if not zips:
        raise SystemExit(f"sem zips em {args.zip_dir}")

    print(f"==> uploading {len(zips)} zips")
    for z in zips:
        size_gb = z.stat().st_size / 1e9
        print(f"  {z.name} ({size_gb:.2f}GB) ...", flush=True)
        t0 = time.time()
        api.upload_file(
            path_or_fileobj=str(z),
            path_in_repo=z.name,
            repo_id=args.repo_id,
            repo_type="dataset",
            token=token,
        )
        elapsed = time.time() - t0
        mbps = (size_gb * 1000) / elapsed if elapsed else 0
        print(f"  {z.name} done in {elapsed:.0f}s ({mbps:.1f} MB/s)", flush=True)

    print(f"\nrepo: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
