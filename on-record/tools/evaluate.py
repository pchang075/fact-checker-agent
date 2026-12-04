"""Evaluate the offline news checker on a small, manually labeled acceptance set."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import checker


def evaluate(cases):
    grouped = defaultdict(Counter)
    for case in cases:
        result = checker.check_submission({"mode": "text", "value": case["input"], "live": False})
        rows = result["claims"]
        expected = case["expected"]
        if len(rows) != len(expected):
            print(f'{case["id"]}: expected {len(expected)} claims, got {len(rows)}')
            grouped[case["group"]]["extraction_mismatch"] += 1
            continue
        counts = grouped[case["group"]]
        for row, target in zip(rows, expected):
            actual = row["verdict"]
            counts["claims"] += 1
            counts["known" if target != "unverified" else "unknown"] += 1
            if target == actual:
                outcome = "correct_decisive" if target != "unverified" else "correct_abstention"
            elif actual == "unverified":
                outcome = "missed_decisive"
            else:
                outcome = "wrong_decisive"
            if actual != "unverified" and not row["sources"]:
                counts["missing_source"] += 1
            counts[outcome] += 1
            print(f'{case["id"]}: {actual:>12}  expected {target:<12}  [{row["method"]}]')
    total = Counter()
    for name, counts in grouped.items():
        total.update(counts)
        print(line(name, counts))
    print(line("ALL", total))
    attempted = total["correct_decisive"] + total["wrong_decisive"]
    print(f'Decisive decisions on {attempted}/{total["claims"]} claims. '
          f'Correct decisive decisions on {total["correct_decisive"]}/{total["known"]} reference-labeled claims.')
    return any(total[key] for key in ("wrong_decisive", "extraction_mismatch", "missing_source"))


def line(name, counts):
    return (f'{name}: n={counts["claims"]}, known={counts["known"]}, '
            f'correct decisive={counts["correct_decisive"]}, '
            f'correct abstentions={counts["correct_abstention"]}, '
            f'missed decisive={counts["missed_decisive"]}, '
            f'wrong decisive={counts["wrong_decisive"]}, '
            f'extraction mismatches={counts["extraction_mismatch"]}, '
            f'missing sources={counts["missing_source"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-semantic", action="store_true", help="disable the optional local inference model")
    args = parser.parse_args()
    cases = json.loads((ROOT / "tests" / "fixtures" / "evaluation.json").read_text(encoding="utf-8"))
    if args.without_semantic:
        with patch.object(checker, "semantic_available", return_value=False):
            print("Semantic inference disabled.\n")
            return int(evaluate(cases))
    print(f"Semantic inference available: {checker.semantic_available()}.\n")
    return int(evaluate(cases))


if __name__ == "__main__":
    raise SystemExit(main())
