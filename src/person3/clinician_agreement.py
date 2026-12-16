import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("../data/LUTSeg")
GOLD = ROOT / "gold_standard"
RATERS = ["user_4", "user_5", "user_6", "user_7", "user_9"]


def dice(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    denominator = a.sum() + b.sum()
    return None if denominator == 0 else float(
        2 * np.logical_and(a, b).sum() / denominator
    )


def main():
    with (GOLD / "manifest.jsonl").open() as f:
        records = [json.loads(line) for line in f if line.strip()]

    with (GOLD / "inter_rater/inter_rater_dice_pairs.csv").open(
        newline="", encoding="utf-8-sig"
    ) as f:
        published = {
            (r["image_key"], frozenset([r["rater_a"], r["rater_b"]])):
            float(r["dice"])
            for r in csv.DictReader(f)
        }

    pairs = []
    wound_scores = []
    tissue_scores = defaultdict(list)
    differences = []

    for record in records:
        image_key = record["image_key"]
        masks = {}

        for rater in RATERS:
            masks[rater] = {
                "tissue": np.asarray(Image.open(ROOT / record[f"{rater}_tissue_mask"])),
                "wound": np.asarray(Image.open(ROOT / record[f"{rater}_wound_mask"]))
            }

        for i, a in enumerate(RATERS):
            for b in RATERS[i + 1:]:
                ta, tb = masks[a]["tissue"], masks[b]["tissue"]
                wa, wb = masks[a]["wound"], masks[b]["wound"]

                if ta.shape != tb.shape or wa.shape != wb.shape:
                    raise ValueError(f"Mask shape mismatch: {image_key}")

                wound = dice(wa > 0, wb > 0)
                wound_scores.append(wound)

                classes = {}
                for class_id in range(1, 6):
                    score = dice(ta == class_id, tb == class_id)
                    classes[str(class_id)] = score
                    if score is not None:
                        tissue_scores[class_id].append(score)

                key = (image_key, frozenset([a, b]))
                reference = published.get(key)
                if reference is not None and wound is not None:
                    differences.append(abs(wound - reference))

                pairs.append({
                    "image_key": image_key,
                    "rater_a": a,
                    "rater_b": b,
                    "wound_dice": wound,
                    "tissue_dice": classes,
                    "released_wound_dice": reference
                })

    result = {
        "images": len(records),
        "raters": RATERS,
        "pairwise_comparisons": len(pairs),
        "mean_pairwise_wound_dice": float(np.mean(wound_scores)),
        "mean_pairwise_tissue_dice_by_class": {
            str(k): float(np.mean(v)) if v else None
            for k, v in tissue_scores.items()
        },
        "released_wound_dice_rows_matched": len(differences),
        "max_absolute_difference_from_released": max(differences) if differences else None,
        "mean_absolute_difference_from_released": float(np.mean(differences)) if differences else None,
        "pairwise_results": pairs
    }

    output = Path("results/person3/clinician_agreement.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))

    print("Images:", len(records))
    print("Pairwise comparisons:", len(pairs))
    print("Mean wound Dice:", result["mean_pairwise_wound_dice"])
    print("Tissue Dice:", result["mean_pairwise_tissue_dice_by_class"])
    print("Released rows matched:", len(differences))
    print("Maximum absolute difference:", result["max_absolute_difference_from_released"])
    print("Saved:", output)


if __name__ == "__main__":
    main()
