"""Install or verify On Record's pinned local English inference models."""

import argparse
import hashlib
import os
import sys
import tempfile
from contextlib import ExitStack
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen


MODEL_DIR = Path(__file__).resolve().parents[1] / "data" / "semantic-model"
SIMILARITY_DIR = MODEL_DIR.with_name("similarity-model")
REVISION = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
SOURCE = f"https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/{REVISION}"
FILES = (
    ("model.onnx", f"{SOURCE}/onnx/model_quint8_avx2.onnx?download=true", 82_823_063,
     "44391a5241a62e0083c1a8899a71e69a092b95aea5ba89e14062925468eceac7"),
    ("tokenizer.json", f"{SOURCE}/tokenizer.json", 1_356_048,
     "82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6"),
    ("config.json", f"{SOURCE}/config.json", 875,
     "8b0e41caff7567c0f53e6983f35591c3dec59507c9173ab125c5823394fb57f3"),
    ("LICENSE.txt", "https://www.apache.org/licenses/LICENSE-2.0.txt", 11_358,
     "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
)
SIMILARITY_REVISION = "d83dd3760b5bfe921f2fe125446b17bf0b7eda8c"
SIMILARITY_SOURCE = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{SIMILARITY_REVISION}"
SIMILARITY_FILES = (
    ("model.onnx", f"{SIMILARITY_SOURCE}/onnx/model_quint8_avx2.onnx?download=true", 23_046_789,
     "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
    ("tokenizer.json", f"{SIMILARITY_SOURCE}/tokenizer.json?download=true", 466_247,
     "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
)
CHUNK_SIZE = 1024 * 1024


def matches(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def download(url, output, size, expected):
    request = Request(url, headers={"User-Agent": "OnRecord-ModelInstaller/1.0"})
    digest = hashlib.sha256()
    written = 0
    with urlopen(request, timeout=45) as response:
        for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
            written += len(chunk)
            if written > size:
                raise ValueError("Download exceeded the expected file size.")
            output.write(chunk)
            digest.update(chunk)
    if written != size or digest.hexdigest() != expected:
        raise ValueError("Download failed the pinned size or SHA-256 check.")


def install(directory, check_only, files=FILES):
    pending = []
    for name, url, size, checksum in files:
        target = directory / name
        if matches(target, size, checksum):
            print(f"Verified {name}")
        else:
            print(f"Missing or mismatched: {name}")
            pending.append((target, url, size, checksum))
    if pending and check_only:
        return False
    if pending:
        directory.mkdir(parents=True, exist_ok=True)
        with ExitStack() as cleanup:
            staged = []
            for target, url, size, checksum in pending:
                print(f"Downloading {target.name} ({size:,} bytes)...", flush=True)
                with tempfile.NamedTemporaryFile(dir=directory, prefix=".model-", delete=False) as output:
                    temp_path = Path(output.name)
                    cleanup.callback(temp_path.unlink, missing_ok=True)
                    download(url, output, size, checksum)
                staged.append((temp_path, target))
            for temp_path, target in staged:
                os.replace(temp_path, target)
                print(f"Installed and verified {target.name}")
    print(f"All {directory.name} files match the pinned release.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check local hashes without downloading anything.")
    parser.add_argument("--with-similarity", action="store_true", help="Include the optional cosine embedding model.")
    args = parser.parse_args()
    try:
        nli_ok = install(MODEL_DIR, args.check)
        similarity_ok = not args.with_similarity or install(SIMILARITY_DIR, args.check, SIMILARITY_FILES)
        return 0 if nli_ok and similarity_ok else 1
    except (OSError, ValueError, HTTPException) as exc:
        print(f"Model installation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
