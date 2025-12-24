from src.eval.iou import iou

def match_predictions(gt_boxes, pred_boxes, iou_thresh=0.5):
    """
    Returns:
        matches: list of (gt, pred, iou)
        unmatched_gt
        unmatched_pred
    """
    matches = []
    used_preds = set()

    for gt in gt_boxes:
        best_iou = 0
        best_pred = None
        best_idx = None

        for i, pred in enumerate(pred_boxes):
            if i in used_preds:
                continue
            if pred["label"] != gt["label"]:
                continue

            iou_val = iou(gt["bbox"], pred["bbox"])
            if iou_val > best_iou:
                best_iou = iou_val
                best_pred = pred
                best_idx = i

        if best_iou >= iou_thresh:
            matches.append((gt, best_pred, best_iou))
            used_preds.add(best_idx)

    unmatched_gt = [
        gt for gt in gt_boxes
        if gt not in [m[0] for m in matches]
    ]

    unmatched_pred = [
        pred for i, pred in enumerate(pred_boxes)
        if i not in used_preds
    ]

    return matches, unmatched_gt, unmatched_pred
