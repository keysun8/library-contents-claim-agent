from __future__ import annotations

import json
import sys
from pathlib import Path
from rapidfuzz import fuzz


def pct_err(pred: float, true: float) -> float:
    return abs(pred - true) / max(abs(true), 1e-6) * 100.0


def evaluate(packet_path: Path, gt_path: Path) -> None:
    pkt = json.loads(packet_path.read_text())
    gt = json.loads(gt_path.read_text())

    # 1. Book count (+/- 5%)
    count_err = pct_err(pkt["totals"]["book_count"], gt["true_book_count"])

    # 2. Title ID (>=70% legible right, <=3% confidently wrong)
    gt_titles = [t.lower() for t in gt["legible_titles"]]
    pred_id = [b for b in pkt["books"] if b["status"] == "identified"]
    matched = 0
    confident_wrong = 0
    for b in pred_id:
        best = max((fuzz.token_set_ratio(b["title"].lower(), g) for g in gt_titles), default=0)
        if best >= 80:
            matched += 1
        elif b["id_confidence"] >= 0.75:
            confident_wrong += 1

    id_recall = (matched / max(len(gt_titles), 1)) * 100.0
    wrong_rate = (confident_wrong / max(len(pkt["books"]), 1)) * 100.0

    # 3. Room areas (<=10% floor, <=15% wall)
    floor_err = pct_err(pkt["room"]["floor_area_m2"], gt["floor_area_m2"])
    wall_err = pct_err(pkt["room"]["wall_area_m2"], gt["wall_area_m2"])

    # 4. Non-book recall (>=80%)
    pred_cats = {it["category"].lower() for it in pkt["items"]}
    gt_cats = [c.lower() for c in gt["non_book_categories"]]
    nb_hits = sum(1 for c in gt_cats if any(fuzz.partial_ratio(c, p) >= 75 for p in pred_cats))
    nb_recall = (nb_hits / max(len(gt_cats), 1)) * 100.0

    rows = [
        ("Book Count Error", f"{count_err:.1f}%", "<= 5%", count_err <= 5.0),
        ("Legible Title Recall", f"{id_recall:.1f}%", ">= 70%", id_recall >= 70.0),
        ("Confidently Wrong Rate", f"{wrong_rate:.1f}%", "<= 3%", wrong_rate <= 3.0),
        ("Non-Book Category Recall", f"{nb_recall:.1f}%", ">= 80%", nb_recall >= 80.0),
        ("Floor Area Error", f"{floor_err:.1f}%", "<= 10%", floor_err <= 10.0),
        ("Wall Area Error", f"{wall_err:.1f}%", "<= 15%", wall_err <= 15.0),
    ]
    print(f"{'Metric':<28} | {'Measured':<10} | {'Pass Bar':<10} | {'Result'}")
    print("-" * 64)
    for name, val, bar, ok in rows:
        print(f"{name:<28} | {val:<10} | {bar:<10} | {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))