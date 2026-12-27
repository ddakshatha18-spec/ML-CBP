import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):

    def __init__(
        self,
        num_classes=6,
        ignore_index=255
    ):
        super().__init__()

        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, logits, targets):

        probs = F.softmax(
            logits,
            dim=1
        )

        valid = targets != self.ignore_index

        safe_targets = targets.clone()
        safe_targets[~valid] = 0

        one_hot = F.one_hot(
            safe_targets,
            num_classes=self.num_classes
        )

        one_hot = one_hot.permute(
            0, 3, 1, 2
        ).float()

        valid = valid.unsqueeze(1)

        probs = probs * valid
        one_hot = one_hot * valid

        intersection = (
            probs * one_hot
        ).sum(dim=(0, 2, 3))

        denominator = (
            probs.sum(dim=(0, 2, 3))
            + one_hot.sum(dim=(0, 2, 3))
        )

        dice = (
            2 * intersection + 1e-6
        ) / (
            denominator + 1e-6
        )

        return 1 - dice.mean()


class CombinedLoss(nn.Module):

    def __init__(
        self,
        num_classes=6,
        ignore_index=255,
        class_weights=None
    ):
        super().__init__()

        self.cross_entropy = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index
        )

        self.dice = DiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index
        )

    def forward(self, logits, targets):

        ce_loss = self.cross_entropy(
            logits,
            targets
        )

        dice_loss = self.dice(
            logits,
            targets
        )

        return ce_loss + dice_loss


class TissueDiceLoss(nn.Module):
    """Dice loss computed over present foreground tissue classes (excluding background class 0)."""

    def __init__(self, num_classes=6, ignore_index=255, background_class=0, eps=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.background_class = background_class
        self.eps = eps

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        valid = targets != self.ignore_index

        safe_targets = targets.clone()
        safe_targets[~valid] = 0

        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        valid = valid.unsqueeze(1)

        probs = probs * valid
        one_hot = one_hot * valid

        intersection = (probs * one_hot).sum(dim=(0, 2, 3))
        gt_sum = one_hot.sum(dim=(0, 2, 3))
        denominator = probs.sum(dim=(0, 2, 3)) + gt_sum

        dice = (2.0 * intersection + self.eps) / (denominator + self.eps)

        # Keep only tissue classes (skip background) that exist in this batch
        mask = torch.arange(self.num_classes, device=logits.device) != self.background_class
        mask = mask & (gt_sum > 0)

        if mask.sum() == 0:
            return logits.sum() * 0.0

        return 1.0 - dice[mask].mean()


class FocalLoss(nn.Module):
    """Down-weights easy pixels (like background) so gradients focus on hard/rare tissue pixels."""

    def __init__(self, weight=None, gamma=2.0, ignore_index=255):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        valid = targets != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0

        ce = ce[valid]
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()


class WeightedCombinedLoss(nn.Module):
    def __init__(self, num_classes=6, ignore_index=255, class_weights=None):
        super().__init__()
        self.cross_entropy = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index,
        )
        self.dice = TissueDiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

    def forward(self, logits, targets):
        return self.cross_entropy(logits, targets) + self.dice(logits, targets)


class FocalDiceLoss(nn.Module):
    def __init__(self, num_classes=6, ignore_index=255, class_weights=None, gamma=2.0):
        super().__init__()
        self.focal = FocalLoss(
            weight=class_weights,
            gamma=gamma,
            ignore_index=ignore_index,
        )
        self.dice = TissueDiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

    def forward(self, logits, targets):
        return self.focal(logits, targets) + self.dice(logits, targets)
