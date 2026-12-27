import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.person3.attention_unet import AttentionUNet
from src.person3.convnext_unet import ConvNeXtUNet
from src.person3.cv_dataset import LUTSegFoldDataset
from src.person3.segmentation_metrics import SegmentationMetrics
from src.person3.unet import UNet


def predict_with_tta(model, images, use_tta=True):
    """Returns averaged class probabilities using original + flip TTA."""
    logits = model(images)
    probs = F.softmax(logits, dim=1)

    if not use_tta:
        return probs

    # 1. Horizontal flip (width dim = 3)
    h_flip = torch.flip(images, dims=[3])
    probs_h = torch.flip(F.softmax(model(h_flip), dim=1), dims=[3])

    # 2. Vertical flip (height dim = 2)
    v_flip = torch.flip(images, dims=[2])
    probs_v = torch.flip(F.softmax(model(v_flip), dim=1), dims=[2])

    # 3. Both horizontal + vertical flip
    hv_flip = torch.flip(images, dims=[2, 3])
    probs_hv = torch.flip(F.softmax(model(hv_flip), dim=1), dims=[2, 3])

    return (probs + probs_h + probs_v + probs_hv) / 4.0


def evaluate_loader(model, loader, device, use_tta=True):
    model.eval()
    metrics = SegmentationMetrics(num_classes=6)

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            probs = predict_with_tta(model, images, use_tta=use_tta)
            metrics.update(probs, masks)

    return metrics.compute()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", choices=["unet", "attention_unet", "convnext_unet"], default="attention_unet")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dataset-root", default=r"C:\Users\bukka\wound_person1\data\LUTSeg")
    parser.add_argument("--folds-file", default="results/person3_cv_folds.json")
    parser.add_argument("--output-file", default=None)
    args = parser.parse_args()

    device = torch.device(args.device)

    with open(args.folds_file) as f:
        fold_data = json.load(f)

    fold = fold_data["folds"][args.fold - 1]
    val_dataset = LUTSegFoldDataset(
        fold["validation_records"],
        dataset_root=args.dataset_root,
        image_size=args.image_size,
        augment=False,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    if args.model == "convnext_unet":
        model = ConvNeXtUNet(num_classes=6, pretrained=True).to(device)
    elif args.model == "attention_unet":
        model = AttentionUNet(in_channels=3, num_classes=6).to(device)
    else:
        model = UNet(in_channels=3, num_classes=6).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    print(f"Checkpoint: {args.checkpoint} (epoch {ckpt.get('epoch')}, fold {ckpt.get('fold')})")
    no_tta = evaluate_loader(model, val_loader, device, use_tta=False)
    with_tta = evaluate_loader(model, val_loader, device, use_tta=True)

    print(f"\nNo TTA  -> tissue_dice = {no_tta['tissue_dice']:.4f} | bg_dice = {no_tta['background_dice']:.4f}")
    print(f"4x TTA  -> tissue_dice = {with_tta['tissue_dice']:.4f} | bg_dice = {with_tta['background_dice']:.4f}")
    delta = with_tta["tissue_dice"] - no_tta["tissue_dice"]
    print(f"Change  -> {delta:+.4f}")

    print("\nPer-class Dice (No TTA vs 4x TTA):")
    for c in no_tta["per_class"]:
        d0 = no_tta["per_class"][c]["dice"]
        d1 = with_tta["per_class"][c]["dice"]
        s0 = f"{d0:.4f}" if d0 is not None else "None  "
        s1 = f"{d1:.4f}" if d1 is not None else "None  "
        print(f"  Class {c}: {s0} -> {s1}")

    if args.output_file:
        out_path = Path(args.output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump({"checkpoint": args.checkpoint, "no_tta": no_tta, "with_tta": with_tta}, f, indent=2)
        print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
