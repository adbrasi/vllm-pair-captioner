"""Zipa um dataset de pares em chunks <= MAX_BYTES, mantendo cada par no
mesmo zip (4 arquivos por par: _A.jpg/_A.txt/_B.jpg/_B.txt).

Uso:
    python zip_dataset.py <SRC_DIR> [DST_DIR] [--max-gb N]

Exemplo:
    python zip_dataset.py /path/to/dataset ./dataset_zips
"""
import argparse
import zipfile
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="pasta com os pares")
    ap.add_argument("dst", nargs="?", default="./dataset_zips")
    ap.add_argument("--max-gb", type=float, default=4.5,
                    help="tamanho máximo por zip em GB (default 4.5, abaixo do teto HF de 5GB)")
    ap.add_argument("--prefix", default="dataset",
                    help="prefixo dos zips (default 'dataset' -> dataset_000.zip, ...)")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    max_bytes = int(args.max_gb * 1e9)

    groups = defaultdict(list)
    for f in sorted(src.iterdir()):
        if not f.is_file():
            continue
        if f.name.startswith(".") or f.suffix not in {".jpg", ".txt"}:
            continue
        stem = f.stem
        base = stem[:-2] if stem.endswith(("_A", "_B")) else stem
        groups[base].append(f)

    print(f"grupos: {len(groups)}")
    total_files = sum(len(v) for v in groups.values())
    print(f"arquivos totais: {total_files}")

    chunk_idx = 0
    chunk_path = dst / f"{args.prefix}_{chunk_idx:03d}.zip"
    zf = zipfile.ZipFile(chunk_path, "w", zipfile.ZIP_STORED, allowZip64=True)
    chunk_size = 0
    chunk_files = 0

    def open_new_chunk() -> None:
        nonlocal chunk_idx, chunk_path, zf, chunk_size, chunk_files
        zf.close()
        print(f"  closed {chunk_path.name} | files={chunk_files} | size={chunk_size/1e9:.2f}GB")
        chunk_idx += 1
        chunk_path = dst / f"{args.prefix}_{chunk_idx:03d}.zip"
        zf = zipfile.ZipFile(chunk_path, "w", zipfile.ZIP_STORED, allowZip64=True)
        chunk_size = 0
        chunk_files = 0

    for base in sorted(groups):
        files = groups[base]
        group_size = sum(f.stat().st_size for f in files)
        if chunk_size + group_size > max_bytes and chunk_files > 0:
            open_new_chunk()
        for f in files:
            zf.write(f, arcname=f.name)
            chunk_size += f.stat().st_size
            chunk_files += 1

    zf.close()
    print(f"  closed {chunk_path.name} | files={chunk_files} | size={chunk_size/1e9:.2f}GB")
    print(f"\ntotal zips: {chunk_idx + 1}")


if __name__ == "__main__":
    main()
