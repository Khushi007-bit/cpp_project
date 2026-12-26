from pathlib import Path
import cv2

root = Path(__file__).resolve().parent.parent
dataset = root / "Indian Currency.v1i.yolov11"

image_dir = dataset / "test" / "images"
label_dir = dataset / "test" / "labels"

if not image_dir.exists() or not label_dir.exists():
    raise SystemExit("Test images or labels folder not found.")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

images = sorted(
    p for p in image_dir.iterdir()
    if p.suffix.lower() in extensions
    and (label_dir / (p.stem + ".txt")).exists()
)

if not images:
    raise SystemExit("No matching images and labels found.")

output_dir = root / "class_previews"
output_dir.mkdir(exist_ok=True)
seen = set()

for image_path in images:
    label_path = label_dir / (image_path.stem + ".txt")

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue

        class_id = int(parts[0])
        if class_id in seen:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        height, width = image.shape[:2]
        x, y, w, h = map(float, parts[1:])
        x1 = max(0, int((x - w / 2) * width))
        y1 = max(0, int((y - h / 2) * height))
        x2 = min(width - 1, int((x + w / 2) * width))
        y2 = min(height - 1, int((y + h / 2) * height))

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(image, f"Class ID: {class_id}",
                    (x1 + 5, max(30, y1 + 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if cv2.imwrite(str(output_dir / f"class_{class_id}.jpg"), image):
            seen.add(class_id)

print("Preview folder:", output_dir)
print("Class IDs previewed:", sorted(seen))