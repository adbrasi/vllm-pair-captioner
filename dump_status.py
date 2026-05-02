"""Gera caption_status.json com lista de processados/pendentes.

Uso:
    python dump_status.py <DATASET_DIR>
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="pasta do dataset (com .processed-*.jsonl)")
    ap.add_argument("--out", default=None, help="caminho do JSON de saida (default: <dataset>/caption_status.json)")
    args = ap.parse_args()

    dataset = Path(args.dataset).resolve()
    booru_cache = dataset / ".booru-cache.json"
    out = Path(args.out) if args.out else dataset / "caption_status.json"

    # mescla TODOS os logs .processed-*.jsonl
    logs = sorted(dataset.glob(".processed-*.jsonl"))
    if not logs:
        print(f"sem logs .processed-*.jsonl em {dataset}")

    all_keys: set[str] = set()
    if booru_cache.exists():
        try:
            all_keys = set(json.loads(booru_cache.read_text()).keys())
        except Exception:
            pass
    if not all_keys:
        # fallback: descobrir pelos arquivos _A.jpg
        all_keys = {p.stem[:-2] for p in dataset.glob("*_A.jpg")}

    processed: set[str] = set()
    for log in logs:
        for line in log.read_text().splitlines():
            if line.strip():
                try:
                    processed.add(json.loads(line)["key"])
                except Exception:
                    pass

    pending = sorted(all_keys - processed)
    processed_list = sorted(all_keys & processed)
    status = {
        "total_pairs": len(all_keys),
        "processed_count": len(processed_list),
        "pending_count": len(pending),
        "logs_seen": [str(p.name) for p in logs],
        "processed": processed_list,
        "pending": pending,
    }
    out.write_text(json.dumps(status, ensure_ascii=False, indent=2))
    print(f"total={status['total_pairs']} processed={status['processed_count']} pending={status['pending_count']}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
