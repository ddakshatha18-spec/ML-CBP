import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def load_training_records(dataset_root):
    metadata_path = dataset_root / "metadata.jsonl"

    if not metadata_path.exists():
        raise FileNotFoundError("Missing metadata.jsonl: {}".format(metadata_path))

    records = [
        json.loads(line)
        for line in metadata_path.read_text().splitlines()
        if line.strip()
    ]

    train_records = [r for r in records if r.get("split") == "train"]

    if not train_records:
        raise ValueError("No training records found in metadata.jsonl")

    for record in train_records:
        for key in ("image_id", "patient_id", "image_file_name", "mask_file_name"):
            if key not in record:
                raise ValueError("Missing {} in record {}".format(key, record))

        for key in ("image_file_name", "mask_file_name"):
            path = dataset_root / record[key]
            if not path.is_file():
                raise FileNotFoundError("Missing dataset file: {}".format(path))

    return train_records


def create_patient_folds(records, n_splits=5, seed=42):
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    patients = defaultdict(list)

    for record in records:
        patients[record["patient_id"]].append(record)

    if len(patients) < n_splits:
        raise ValueError("Not enough patients for {} folds".format(n_splits))

    patient_ids = list(patients)
    rng = random.Random(seed)
    rng.shuffle(patient_ids)

    patient_ids.sort(key=lambda p: len(patients[p]), reverse=True)

    folds = [[] for _ in range(n_splits)]
    fold_sizes = [0] * n_splits

    for patient_id in patient_ids:
        target_fold = min(
            range(n_splits),
            key=lambda index: (fold_sizes[index], index)
        )
        folds[target_fold].append(patient_id)
        fold_sizes[target_fold] += len(patients[patient_id])

    results = []

    all_patient_ids = set(patients)

    for fold_index, validation_patients in enumerate(folds):
        validation_patient_set = set(validation_patients)
        training_patients = all_patient_ids - validation_patient_set

        train_records = [
            r for r in records
            if r["patient_id"] in training_patients
        ]

        validation_records = [
            r for r in records
            if r["patient_id"] in validation_patient_set
        ]

        results.append({
            "fold": fold_index + 1,
            "train_patient_ids": sorted(training_patients),
            "validation_patient_ids": sorted(validation_patient_set),
            "train_image_ids": sorted(r["image_id"] for r in train_records),
            "validation_image_ids": sorted(r["image_id"] for r in validation_records),
            "train_records": train_records,
            "validation_records": validation_records,
            "train_image_count": len(train_records),
            "validation_image_count": len(validation_records),
        })

    return results


def validate_folds(folds, records):
    original_ids = {r["image_id"] for r in records}
    validation_ids = []

    for fold in folds:
        train_patients = set(fold["train_patient_ids"])
        validation_patients = set(fold["validation_patient_ids"])

        if train_patients & validation_patients:
            raise AssertionError("Patient leakage in fold {}".format(fold["fold"]))

        if train_patients | validation_patients != {
            r["patient_id"] for r in records
        }:
            raise AssertionError("Patient coverage error in fold {}".format(fold["fold"]))

        train_ids = set(fold["train_image_ids"])
        val_ids = set(fold["validation_image_ids"])

        if train_ids & val_ids:
            raise AssertionError("Image leakage in fold {}".format(fold["fold"]))

        if train_ids | val_ids != original_ids:
            raise AssertionError("Image coverage error in fold {}".format(fold["fold"]))

        validation_ids.extend(val_ids)

    if len(validation_ids) != len(original_ids):
        raise AssertionError("Each image must appear in validation exactly once")

    if set(validation_ids) != original_ids:
        raise AssertionError("Some images are missing from validation folds")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        default="../data/LUTSeg",
        help="Path to LUTSeg dataset"
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="results/person3_cv_folds.json"
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    records = load_training_records(dataset_root)

    folds = create_patient_folds(
        records,
        n_splits=args.folds,
        seed=args.seed
    )

    validate_folds(folds, records)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({
        "dataset": "LUTSeg",
        "dataset_version": "1.0.0",
        "seed": args.seed,
        "n_splits": args.folds,
        "source_split": "train",
        "total_images": len(records),
        "total_patients": len(set(r["patient_id"] for r in records)),
        "folds": folds,
    }, indent=2))

    print("Patient-level cross-validation splits created.")
    print("Images:", len(records))
    print("Patients:", len(set(r["patient_id"] for r in records)))
    print("Folds:", len(folds))

    for fold in folds:
        print(
            "Fold {}: train={} images, validation={} images, "
            "train_patients={}, validation_patients={}".format(
                fold["fold"],
                fold["train_image_count"],
                fold["validation_image_count"],
                len(fold["train_patient_ids"]),
                len(fold["validation_patient_ids"])
            )
        )

    print("Validated: no patient leakage; every image appears in one validation fold.")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
