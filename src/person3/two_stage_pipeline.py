"""Two-stage inference derived from a six-class tissue segmentation model."""
import torch


def two_stage_predict(logits, wound_threshold=0.5):
    """Return wound localization and tissue classes from six-class logits.

    Stage 1: localize wound pixels using total foreground probability.
    Stage 2: classify tissue within the localized wound region.

    This is an inference decomposition of one model, not a separately
    trained binary localization network.
    """
    if logits.ndim != 4:
        raise ValueError("logits must have shape [B, C, H, W]")
    if logits.shape[1] != 6:
        raise ValueError("Expected six classes")
    if not 0.0 <= wound_threshold <= 1.0:
        raise ValueError("wound_threshold must be between 0 and 1")

    probabilities = torch.softmax(logits, dim=1)
    wound_probability = probabilities[:, 1:, :, :].sum(dim=1)
    wound_mask = wound_probability >= wound_threshold

    tissue_prediction = torch.argmax(logits[:, 1:, :, :], dim=1) + 1
    tissue_prediction = torch.where(
        wound_mask,
        tissue_prediction,
        torch.zeros_like(tissue_prediction),
    )

    return {
        "wound_probability": wound_probability,
        "wound_mask": wound_mask,
        "tissue_prediction": tissue_prediction,
    }
