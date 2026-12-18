#!/usr/bin/env python3

"""Recompute standard STRIP metrics in saved JSON summaries.

This script scans a results root for detection_result.json files, recomputes
TN/FP/FN/TP-derived metrics from the raw counts, and updates the files in place.
It is meant to fix previously written summaries without rerunning inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple


METRIC_KEYS = ("TPR", "FPR", "precision", "acc", "recall", "f1")


def recompute_metrics(payload: Dict) -> Dict:
    tn = int(payload["TN"])
    fp = int(payload["FP"])
    fn = int(payload["FN"])
    tp = int(payload["TP"])

    total = tn + fp + fn + tp
    tpr = tp / (tp + fn) if (tp + fn) != 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) != 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) != 0 else 0.0
    acc = (tp + tn) / total if total != 0 else 0.0
    recall = tpr
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0.0

    payload["TN"] = tn
    payload["FP"] = fp
    payload["FN"] = fn
    payload["TP"] = tp
    payload["TPR"] = tpr
    payload["FPR"] = fpr
    payload["precision"] = precision
    payload["acc"] = acc
    payload["recall"] = recall
    payload["f1"] = f1

    payload["total"] = total
    payload["poisoned_count"] = tp + fn
    payload["clean_detect_count"] = tn + fp
    payload["suspected_count"] = tp + fp

    return payload


def iter_result_files(root: Path) -> Iterable[Path]:
    yield from root.rglob("detection_result.json")


def process_file(path: Path, dry_run: bool = False) -> Tuple[bool, Dict]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    updated = recompute_metrics(payload)

    if not dry_run:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(updated, handle, indent=2)
            handle.write("\n")

    return True, updated


def main() -> int:
    parser = argparse.ArgumentParser(description="Recompute STRIP JSON metrics in place")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("sota_results"),
        help="Root folder containing detection_result.json files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would change without writing files",
    )
    args = parser.parse_args()

    if not args.root.exists():
        raise FileNotFoundError(f"Root directory not found: {args.root}")

    files = list(iter_result_files(args.root))
    if not files:
        print(f"No detection_result.json files found under {args.root}")
        return 0

    changed = 0
    for path in files:
        _, updated = process_file(path, dry_run=args.dry_run)
        changed += 1
        print(
            f"{path}: TN={updated['TN']} FP={updated['FP']} FN={updated['FN']} TP={updated['TP']} "
            f"TPR={updated['TPR']:.6f} FPR={updated['FPR']:.6f} "
            f"precision={updated['precision']:.6f} acc={updated['acc']:.6f} f1={updated['f1']:.6f}"
        )

    mode = "would update" if args.dry_run else "updated"
    print(f"{mode} {changed} file(s) under {args.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())