import pytest
import torch

from src.person3.two_stage_pipeline import two_stage_predict


def test_two_stage_output_shapes_and_labels():
    logits = torch.zeros(2, 6, 16, 16)
    logits[:, 0] = 2.0
    logits[:, 2, 4:12, 4:12] = 5.0

    result = two_stage_predict(logits, wound_threshold=0.5)

    assert result["wound_probability"].shape == (2, 16, 16)
    assert result["wound_mask"].shape == (2, 16, 16)
    assert result["tissue_prediction"].shape == (2, 16, 16)
    assert set(torch.unique(result["tissue_prediction"]).tolist()) <= {0, 2}


def test_two_stage_background_when_foreground_probability_is_low():
    logits = torch.zeros(1, 6, 8, 8)
    logits[:, 0] = 10.0

    result = two_stage_predict(logits, wound_threshold=0.5)

    assert not result["wound_mask"].any()
    assert torch.all(result["tissue_prediction"] == 0)


def test_two_stage_rejects_invalid_input():
    with pytest.raises(ValueError):
        two_stage_predict(torch.zeros(1, 5, 8, 8))

    with pytest.raises(ValueError):
        two_stage_predict(torch.zeros(1, 6, 8, 8), wound_threshold=1.5)
