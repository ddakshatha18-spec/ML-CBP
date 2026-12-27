import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.person3.cv_dataset import LUTSegFoldDataset
from src.person3.losses import CombinedLoss, WeightedCombinedLoss, FocalDiceLoss
from src.person3.segmentation_metrics import SegmentationMetrics
from src.person3.unet import UNet
from src.person3.attention_unet import AttentionUNet
from src.person3.convnext_unet import ConvNeXtUNet
from src.person3.attention_unet import AttentionUNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(requested):
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    device = torch.device(requested)

    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    return device


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    max_batches=None
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    batches = 0
    metrics = SegmentationMetrics(num_classes=6)

    for batch_index, (images, masks) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        images = images.to(device)
        masks = masks.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, masks)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite loss at batch {}".format(batch_index)
                )

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        batches += 1
        metrics.update(outputs.detach(), masks)

    if batches == 0:
        raise RuntimeError("No batches were processed")

    return {
        "loss": total_loss / batches,
        "batches": batches,
        "metrics": metrics.compute()
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--model", choices=["unet", "attention_unet", "convnext_unet"], default="unet")
    parser.add_argument("--loss", choices=["combined", "weighted_combined", "focal_dice"], default="combined")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument(
    "--dataset-root",
    default=r"C:\Users\bukka\wound_person1\data\LUTSeg"
)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument(
        "--folds-file",
        default="results/person3_cv_folds.json"
    )
    parser.add_argument(
        "--output-dir",
        default="results/person3/cv"
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")

    set_seed(args.seed)
    device = get_device(args.device)

    with open(args.folds_file) as f:
        fold_data = json.load(f)

    if args.fold < 1 or args.fold > len(fold_data["folds"]):
        raise ValueError("Requested fold does not exist")

    fold = fold_data["folds"][args.fold - 1]

    train_dataset = LUTSegFoldDataset(
    fold["train_records"],
    dataset_root=args.dataset_root,
    image_size=args.image_size,
    augment=True
)

    val_dataset = LUTSegFoldDataset(
    fold["validation_records"],
    dataset_root=args.dataset_root,
    image_size=args.image_size,
    augment=False
)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    if args.model == "convnext_unet":
        model = ConvNeXtUNet(
            num_classes=6,
            pretrained=True
        ).to(device)
    elif args.model == "attention_unet":
        model = AttentionUNet(
            in_channels=3,
            num_classes=6
        ).to(device)
    else:
        model = UNet(
            in_channels=3,
            num_classes=6
        ).to(device)

    if args.loss in ("weighted_combined", "focal_dice"):
        counts = np.zeros(6, dtype=np.float64)
        for _, m in train_dataset:
            arr = m.numpy()
            for c in range(6):
                counts[c] += np.sum(arr == c)
        total = counts.sum()
        weights = np.zeros(6, dtype=np.float32)
        for c in range(6):
            if counts[c] > 0:
                weights[c] = total / (6.0 * counts[c])
        # Cap extreme weights so rare classes help without destabilizing training
        weights = np.clip(weights, 0.5, 10.0)
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        print("Class weights:", [round(float(w), 2) for w in weights])
    else:
        class_weights = None

    if args.loss == "weighted_combined":
        criterion = WeightedCombinedLoss(num_classes=6, class_weights=class_weights)
    elif args.loss == "focal_dice":
        criterion = FocalDiceLoss(num_classes=6, class_weights=class_weights)
    else:
        criterion = CombinedLoss(num_classes=6)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate
    )

    output_dir = Path(args.output_dir) / (
        "fold_{}".format(args.fold)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    best_dice = -1.0
    history = []

    print("Device:", device)
    print("Model:", args.model)
    print("Loss:", args.loss)
    print("Fold:", args.fold)
    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Image size:", args.image_size)
    print("Seed:", args.seed)

    for epoch in range(1, args.epochs + 1):
        train_result = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            max_batches=args.max_train_batches
        )

        val_result = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            max_batches=args.max_val_batches
        )

        val_dice = val_result["metrics"]["tissue_dice"]

        record = {
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "validation_loss": val_result["loss"],
            "train_batches": train_result["batches"],
            "validation_batches": val_result["batches"],
            "validation_metrics": val_result["metrics"]
        }
        history.append(record)

        print(
            "Epoch {}/{} | train_loss={:.4f} | "
            "val_loss={:.4f} | tissue_dice={}".format(
                epoch,
                args.epochs,
                train_result["loss"],
                val_result["loss"],
                (
                    "{:.4f}".format(val_dice)
                    if val_dice is not None else "undefined"
                )
            )
        )

        if val_dice is not None and val_dice > best_dice:
            best_dice = val_dice

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "fold": args.fold,
                    "seed": args.seed,
                    "best_validation_tissue_dice": best_dice,
                    "config": vars(args)
                },
                output_dir / "best_model.pth"
            )

        if device.type == "mps":
            torch.mps.synchronize()

    summary = {
        "experiment": "LUTSeg patient-level cross-validation",
        "fold": args.fold,
        "seed": args.seed,
        "device": str(device),
        "training_images": len(train_dataset),
        "validation_images": len(val_dataset),
        "config": vars(args),
        "best_validation_tissue_dice": (
            best_dice if best_dice >= 0 else None
        ),
        "history": history,
        "run_complete": (
            args.max_train_batches is None
            and args.max_val_batches is None
        ),
        "limited_batches": (
            args.max_train_batches is not None
            or args.max_val_batches is not None
        )
    }

    with open(output_dir / "training_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved results:", output_dir / "training_results.json")

    if (output_dir / "best_model.pth").exists():
        print("Saved checkpoint:", output_dir / "best_model.pth")
    else:
        print("No checkpoint saved: validation tissue Dice was undefined.")


if __name__ == "__main__":
    main()


