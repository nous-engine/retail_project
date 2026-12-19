import numpy as np
import pytest
from src.evaluation.recognition_eval import (
    RecognitionPredictions,
    calibrate_rejection_threshold,
    evaluate_recognition,
)


def test_perfect_open_set_ordering() -> None:
    predictions = RecognitionPredictions(
        np.array([0, 1, -1, -1]), np.array([0, 1, 0, 1]), np.array([1.0, 1.0, 0.0, 0.0])
    )
    metrics = evaluate_recognition(predictions)
    assert metrics.top1 == metrics.oscr == metrics.auroc == metrics.aupr == 1.0
    assert metrics.fpr_at_95_tpr == metrics.ece == 0.0
    assert calibrate_rejection_threshold(predictions, split="val", max_unknown_accept_rate=0) > 0


def test_tied_scores_are_order_invariant_and_calibration_is_validation_only() -> None:
    predictions = RecognitionPredictions(np.array([0, -1]), np.array([0, 0]), np.array([0.5, 0.5]))
    metrics = evaluate_recognition(predictions)
    assert metrics.oscr == metrics.auroc == 0.5
    assert metrics.fpr_at_95_tpr == 1.0
    threshold = calibrate_rejection_threshold(predictions, split="val", max_unknown_accept_rate=0)
    assert threshold > 0.5
    with pytest.raises(ValueError, match="validation only"):
        calibrate_rejection_threshold(predictions, split="test", max_unknown_accept_rate=0)
