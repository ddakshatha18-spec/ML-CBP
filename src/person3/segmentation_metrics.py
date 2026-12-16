import torch


class SegmentationMetrics:
    def __init__(self, num_classes=6, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.confusion = torch.zeros(
            (self.num_classes, self.num_classes),
            dtype=torch.int64
        )

    @torch.no_grad()
    def update(self, predictions, targets):
        if predictions.ndim == 4:
            predictions = predictions.argmax(dim=1)

        if predictions.shape != targets.shape:
            raise ValueError(
                "Prediction and target shapes differ: {} vs {}".format(
                    tuple(predictions.shape),
                    tuple(targets.shape)
                )
            )

        predictions = predictions.detach().to(
            device="cpu", dtype=torch.int64
        ).reshape(-1)

        targets = targets.detach().to(
            device="cpu", dtype=torch.int64
        ).reshape(-1)

        valid = (
            (targets != self.ignore_index)
            & (targets >= 0)
            & (targets < self.num_classes)
        )

        predictions = predictions[valid]
        targets = targets[valid]

        if predictions.numel() == 0:
            return

        if (
            (predictions < 0).any()
            or (predictions >= self.num_classes).any()
        ):
            raise ValueError("Predictions contain invalid class IDs")

        encoded = targets * self.num_classes + predictions

        batch_confusion = torch.bincount(
            encoded,
            minlength=self.num_classes ** 2
        ).reshape(self.num_classes, self.num_classes)

        self.confusion += batch_confusion

    def compute(self):
        matrix = self.confusion.to(torch.float64)

        true_pixels = matrix.sum(dim=1)
        predicted_pixels = matrix.sum(dim=0)
        true_positive = matrix.diag()

        dice_denominator = true_pixels + predicted_pixels
        iou_denominator = (
            true_pixels + predicted_pixels - true_positive
        )

        dice = []
        iou = []

        for class_id in range(self.num_classes):
            if dice_denominator[class_id] == 0:
                dice.append(None)
            else:
                score = (
                    2 * true_positive[class_id]
                    / dice_denominator[class_id]
                )
                dice.append(float(score))

            if iou_denominator[class_id] == 0:
                iou.append(None)
            else:
                score = (
                    true_positive[class_id]
                    / iou_denominator[class_id]
                )
                iou.append(float(score))

        foreground_dice = [
            dice[class_id]
            for class_id in range(1, self.num_classes)
            if dice[class_id] is not None
        ]

        tissue_dice = (
            sum(foreground_dice) / len(foreground_dice)
            if foreground_dice else None
        )

        valid_pixels = int(matrix.sum().item())
        correct_pixels = int(true_positive.sum().item())

        pixel_accuracy = (
            correct_pixels / valid_pixels
            if valid_pixels else None
        )

        return {
            "num_classes": self.num_classes,
            "ignore_index": self.ignore_index,
            "valid_pixels": valid_pixels,
            "confusion_matrix": self.confusion.tolist(),
            "per_class": {
                str(class_id): {
                    "dice": dice[class_id],
                    "iou": iou[class_id],
                    "ground_truth_pixels": int(true_pixels[class_id]),
                    "predicted_pixels": int(predicted_pixels[class_id])
                }
                for class_id in range(self.num_classes)
            },
            "background_dice": dice[0],
            "tissue_dice": tissue_dice,
            "pixel_accuracy": pixel_accuracy
        }
