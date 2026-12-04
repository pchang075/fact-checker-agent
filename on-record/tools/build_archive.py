"""Build the compact offline search index from the AVeriTeC training split."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "ae5eda7c42ddf1695ef185a7ba1bc716928f5adf57103e4f78aae5f9afe00f9c"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("download", type=Path, help="original AVeriTeC data/train.json")
    args = parser.parse_args()
    raw = args.download.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA256:
        parser.error("Unexpected dataset revision. See data/NOTICE.md for the pinned download.")
    rows = []
    for entry in json.loads(raw):
        claim = entry["claim"].strip()
        url = entry["fact_checking_article"].strip()
        if claim and urlsplit(url).scheme in {"http", "https"}:
            rows.append({
                "claim": claim, "date": entry["claim_date"], "label": entry["label"],
                "reason": entry["justification"].strip(), "review": url,
            })
    destination = ROOT / "data" / "averitec.jsonl"
    destination.parent.mkdir(exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"Wrote {len(rows)} review records.")


if __name__ == "__main__":
    main()
