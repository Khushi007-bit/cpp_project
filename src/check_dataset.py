from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent.parent
dataset = root / "Indian Currency.v1i.yolov11"

for split in ["train", "test"]:
    labels = dataset / split / "labels"
    if not labels.exists():
        print(f"{split}: labels folder not found")
        continue

    counts = Counter()
    files = list(labels.glob("*.txt"))

    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts:
                counts[parts[0]] += 1

    print(f"\n{split.upper()}")
    print("Label files:", len(files))
    for class_id, count in sorted(counts.items()):
        print(f"Class ID {class_id}: {count} boxes")