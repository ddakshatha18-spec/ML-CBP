import pytest
import torch

from src.person3.segmentation_metrics import SegmentationMetrics


def test_perfect_prediction():
    targets = torch.tensor([[[0, 1], [2, 2]]])
    predictions = targets.clone()

    metrics = SegmentationMetrics(num_classes=3)
    metrics.update(predictions, targets)
    result = metrics.compute()

    assert result["background_dice"] == pytest.approx(1.0)
    assert result["tissue_dice"] == pytest.approx(1.0)
    assert result["pixel_accuracy"] == pytest.approx(1.0)


def test_ignore_index_is_excluded():
    targets = torch.tensor([[[0, 1], [255, 2]]])
    predictions = torch.tensor([[[0, 1], [0, 0]]])

    metrics = SegmentationMetrics(num_classes=3)
    metrics.update(predictions, targets)
    result = metrics.compute()

    assert result["valid_pixels"] == 3
    assert result["pixel_accuracy"] == pytest.approx(2 / 3)


def test_absent_classes_are_undefined():
    targets = torch.tensor([[[0, 1], [0, 1]]])
    predictions = targets.clone()

    metrics = SegmentationMetrics(num_classes=3)
    metrics.update(predictions, targets)
    result = metrics.compute()

    assert result["per_class"]["2"]["dice"] is None
    assert result["per_class"]["2"]["iou"] is None
    assert result["tissue_dice"] == pytest.approx(1.0)


def test_false_positive_is_penalized():
    targets = torch.tensor([[[0, 1], [0, 1]]])
    predictions = torch.tensor([[[0, 1], [2, 1]]])

    metrics = SegmentationMetrics(num_classes=3)
    metrics.update(predictions, targets)
    result = metrics.compute()

    assert result["per_class"]["2"]["dice"] == pytest.approx(0.0)
    assert result["tissue_dice"] == pytest.approx(0.5)


def test_logits_are_supported():
    targets = torch.tensor([[[0, 1], [1, 0]]])
    logits = torch.nn.functional.one_hot(
        targets, num_classes=3
    ).permute(0, 3, 1, 2).float()

    metrics = SegmentationMetrics(num_classes=3)
    metrics.update(logits, targets)
    result = metrics.compute()

    assert result["tissue_dice"] == pytest.approx(1.0)
