from src.evaluation.integrated_recognition import RpcDetection, RpcGroundTruth, decompose_image


def test_i1_separates_misses_wrong_skus_and_duplicate_detections() -> None:
    gt = [
        RpcGroundTruth(x1=0, y1=0, x2=10, y2=10, sku_id=1, recognized_sku_id=1),
        RpcGroundTruth(x1=20, y1=0, x2=30, y2=10, sku_id=2, recognized_sku_id=2),
        RpcGroundTruth(x1=40, y1=0, x2=50, y2=10, sku_id=3, recognized_sku_id=3),
    ]
    predictions = [
        RpcDetection(x1=0, y1=0, x2=10, y2=10, score=0.9, recognized_sku_id=1),
        RpcDetection(x1=20, y1=0, x2=30, y2=10, score=0.8, recognized_sku_id=1),
        RpcDetection(x1=0, y1=0, x2=10, y2=10, score=0.7, recognized_sku_id=1),
    ]
    result = decompose_image(gt, predictions)
    assert result.gt_crop_correct == 3
    assert result.matched_correct == 1
    assert result.matched_recognition_errors == 1
    assert result.localization_misses == 1
    assert result.unmatched_detections == 1
