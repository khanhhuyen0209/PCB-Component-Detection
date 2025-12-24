import cv2
import json
from pathlib import Path

def crop_objects(split_dir: Path):
    img_dir = split_dir / "img"
    ann_dir = split_dir / "ann_norm"
    crop_dir = split_dir / "crops"
    crop_dir.mkdir(exist_ok=True)

    for ann_file in ann_dir.glob("*.json"):
        img_name = ann_file.name[:-5] 
        img_path = img_dir / img_name

        if not img_path.exists():
            print(f"[WARN] Image not found: {img_path}")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Cannot read image: {img_path}")
            continue

        h, w = img.shape[:2]

        with open(ann_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        for i, obj in enumerate(data.get("objects", [])):
            label = obj["classTitle"]
            out_dir = crop_dir / label
            out_dir.mkdir(exist_ok=True)

            (x1, y1), (x2, y2) = obj["points"]["exterior"]

            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(x2)), min(h, int(y2))

            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            out_name = f"{ann_file.stem}_{i}.jpg"
            cv2.imwrite(str(out_dir / out_name), crop)

def main():
    root = Path("dataset")
    for split in ["train", "validation"]: 
        crop_objects(root / split)

if __name__ == "__main__":
    main()
