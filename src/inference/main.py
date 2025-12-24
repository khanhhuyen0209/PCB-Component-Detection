# Bản cũ
import cv2
import json
from pathlib import Path
from collections import defaultdict
import os

from src.preprocess.candidates import detect_candidates
from src.features.measure import measure_features
from src.rules.rule_engine import RuleEngine
from src.eval.iou import iou
from src.eval.matcher import match_predictions
from src.eval.metrics import compute_metrics

IMG_DIR = Path("dataset/validation/img")
GT_DIR  = Path("dataset/validation/ann")
OUT_DIR = Path("outputs/rule_based")
OUT_DIR.mkdir(parents=True, exist_ok=True)

engine = RuleEngine("configs/thresholds.yaml")

# ===============================
# INFERENCE
# ===============================
predictions = {}

img_paths = list(IMG_DIR.glob("*.jpg")) + list(IMG_DIR.glob("*.png"))
print("Found images:", len(img_paths))

for img_path in img_paths:
    img = cv2.imread(str(img_path))
    if img is None:
        print("Failed to load:", img_path)
        continue

    boxes = detect_candidates(img)
    preds = []

    print(img_path.name, "candidates:", len(boxes))

    for (x, y, w, h) in boxes:
        crop = img[y:y+h, x:x+w]
        if crop.size == 0:
            continue

        feats = measure_features(crop)
        label = engine.classify(feats)

        if label != "unknown":
            preds.append({
                "label": label.lower(),
                "bbox": (x, y, w, h)
            })

            cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(img, label, (x, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

    predictions[img_path.stem] = preds
    cv2.imwrite(str(OUT_DIR / img_path.name), img)

print("Inference done.")

# ===============================
# LOAD GROUND TRUTH
# ===============================
gt_all = {}

for gt_path in GT_DIR.glob("*.json"):
    with open(gt_path) as f:
        data = json.load(f)

    gt_boxes = []
    for obj in data["objects"]:
        (x1, y1), (x2, y2) = obj["points"]["exterior"]
        gt_boxes.append({
            "label": obj["classTitle"].lower(),
            "bbox": (x1, y1, x2-x1, y2-y1)
        })

    gt_all[gt_path.stem] = gt_boxes

# ===============================
# EVALUATION
# ===============================
stats = defaultdict(lambda: {"tp":0, "fp":0, "fn":0})
ious = []

for image_id, gt_boxes in gt_all.items():
    pred_boxes = predictions.get(image_id, [])

    matches, unmatched_gt, unmatched_pred = match_predictions(
        gt_boxes, pred_boxes, iou_thresh=0.5
    )

    for gt, pred, iou_val in matches:
        stats[gt["label"]]["tp"] += 1
        ious.append(iou_val)

    for gt in unmatched_gt:
        stats[gt["label"]]["fn"] += 1

    for pred in unmatched_pred:
        stats[pred["label"]]["fp"] += 1

# ===============================
# METRICS
# ===============================
print("\n=== RULE-BASED RESULTS ===")

if ious:
    print(f"Mean IoU: {sum(ious)/len(ious):.3f}")
else:
    print("No IoU matches.")

metrics = compute_metrics(stats)

for cls, m in metrics.items():
    print(f"{cls:12s} | P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
