import cv2
import argparse
import os
import csv
from preprocess.pcb_preprocess import Preprocessor
from preprocess.candidates import CandidateDetector
from rules.rule_engine import RuleEngine

def run_pipeline(image_path, out_dir="out", color_yaml="color_threshold.yaml", bbox_yaml="bbox.yaml",
                 rules_yaml=None, visualize=False, show=False):
    os.makedirs(out_dir, exist_ok=True)
    prep = Preprocessor(color_yaml=color_yaml)
    det = CandidateDetector(bbox_yaml=bbox_yaml)

    rule_engine = None
    if rules_yaml:
        try:
            rule_engine = RuleEngine(rules_yaml)
            print(f"Loaded rules from {rules_yaml}: classes={list(rule_engine.rules.keys())}")
        except FileNotFoundError:
            print(f"Rules file not found: {rules_yaml}. Continuing without classification.")

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    # 1) Preprocessing
    pcb = prep.extract_and_deskew_pcb(img, visualize=visualize)
    mask = prep.pcb_mask_and_threshold(pcb_img_bgr=pcb, visualize=visualize)

    # 2) Detection
    components, vis_img, pcb_th_used = det.detect(pcb, pcb_th=mask, visualize=visualize)

    # 3) Classification (rule-based) if rule_engine provided
    class_counts = {}
    rows = []
    for i, c in enumerate(components):
        x,y,w,h = c['bbox']
        feats = {
            "area": float(c.get('area', w*h)),
            "width": float(w),
            "height": float(h),
            "aspect_ratio": float(w) / (h + 1e-9),
            "solidity": float(c.get('solidity', 0.0)),
            "extent": float(c.get('extent', 0.0)),
            "edge_density": float(c.get('edge_density', 0.0)),
            "color_std": float(c.get('color_std', 0.0)),
            "circularity": float(c.get('circularity', 0.0)),
            "score": float(c.get('score', 0.0))
        }

        if rule_engine:
            # you can pass a priority list or let the engine use the YAML order
            label = rule_engine.classify(feats)
        else:
            label = "unknown"

        c['label'] = label
        class_counts[label] = class_counts.get(label, 0) + 1

        # annotate vis image with label
        cv2.putText(vis_img, label, (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,128,255), 2)
        # prepare CSV row
        rows.append({
            "idx": i,
            "label": label,
            "x": x, "y": y, "w": w, "h": h,
            "area": feats["area"],
            "score": feats["score"]
        })

    # Save visualization and mask
    vis_path = os.path.join(out_dir, "detections_vis_labeled.png")
    mask_path = os.path.join(out_dir, "pcb_mask.png")
    cv2.imwrite(vis_path, vis_img)
    cv2.imwrite(mask_path, pcb_th_used)
    print(f"Saved visualization to {vis_path}")
    print(f"Saved mask to {mask_path}")

    # Save crops with label in filename
    crops_dir = os.path.join(out_dir, "crops")
    os.makedirs(crops_dir, exist_ok=True)
    saved = det.save_component_crops(pcb, components=components, out_dir=crops_dir, pad=8)
    # move/rename saved files to include label
    for item in saved:
        path = item['path']
        # find corresponding component by bbox & area (simple mapping)
        for c in components:
            if c['area'] == item['area'] and c['bbox'] == item['bbox']:
                label = c.get('label', 'unknown')
                base = os.path.basename(path)
                new_name = f"{os.path.splitext(base)[0]}_{label}.png"
                new_path = os.path.join(crops_dir, new_name)
                try:
                    os.replace(path, new_path)
                    item['path'] = new_path
                except Exception:
                    pass
                break

    # Save CSV metadata
    csv_path = os.path.join(out_dir, "components.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["idx","label","x","y","w","h","area","score"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"Saved {len(rows)} metadata rows to {csv_path}")

    # print class summary
    print("Class counts:", class_counts)

    if show:
        cv2.imshow("Detections", vis_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="out")
    p.add_argument("--color-yaml", default="color_threshold.yaml")
    p.add_argument("--bbox-yaml", default="bbox.yaml")
    p.add_argument("--rules-yaml", default=None, help="Path to rules YAML for RuleEngine (optional)")
    p.add_argument("--visualize", action="store_true")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()
    run_pipeline(args.image, out_dir=args.out, color_yaml=args.color_yaml, bbox_yaml=args.bbox_yaml,
                 rules_yaml=args.rules_yaml, visualize=args.visualize, show=args.show)