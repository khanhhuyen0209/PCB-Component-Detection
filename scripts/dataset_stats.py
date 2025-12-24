import json
from collections import Counter
from pathlib import Path

def collect_stats(split_dir):
    ann_dir = split_dir / "ann_norm"
    counter = Counter()

    for ann_file in ann_dir.glob("*.json"):
        with open(ann_file) as f:
            data = json.load(f)
        for obj in data["objects"]:
            counter[obj["classTitle"]] += 1

    return counter

def main():
    root = Path("dataset")
    total = Counter()

    for split in ["train", "validation", "test"]:
        stats = collect_stats(root / split)
        print(f"\n[{split.upper()}]")
        for k, v in stats.items():
            print(f"{k}: {v}")
        total += stats

    print("\n[TOTAL]")
    for k, v in total.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()

# [TRAIN]
# resistor: 960
# mosfet: 1098
# transformer: 2162
# capacitor: 4040
# mov: 1094
# [VALIDATION]
# resistor: 194
# transformer: 385
# capacitor: 792
# mosfet: 197
# mov: 197
#
# [TEST]
#
# [TOTAL]
# resistor: 1154
# mosfet: 1295
# transformer: 2547
# capacitor: 4832
# mov: 1291