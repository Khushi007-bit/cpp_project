from pathlib import Path
from PIL import Image, ImageOps
import random
import hashlib

# Original dataset
base = Path("fake_note_dataset/archive (10)/data/data")

# New processed dataset
output = Path("real_fake_processed")

random.seed(42)
extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

for label in ["real", "fake"]:
    folder = base / label

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    images = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )

    unique_images = []
    seen = set()
    skipped = 0

    # Check images and remove exact pixel duplicates
    for path in images:
        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                digest = hashlib.sha256(
                    str(img.size).encode() + img.tobytes()
                ).hexdigest()

            if digest not in seen:
                seen.add(digest)
                unique_images.append(path)
            else:
                skipped += 1

        except (OSError, ValueError):
            skipped += 1

    random.shuffle(unique_images)

    n = len(unique_images)
    train_end = int(n * 0.70)
    val_end = train_end + int(n * 0.15)

    splits = {
        "train": unique_images[:train_end],
        "val": unique_images[train_end:val_end],
        "test": unique_images[val_end:]
    }

    print(f"\nClass: {label}")
    print(f"Original files: {len(images)}")
    print(f"Unique images: {n}")
    print(f"Skipped: {skipped}")

    for split, paths in splits.items():
        destination = output / split / label
        destination.mkdir(parents=True, exist_ok=True)

        for i, path in enumerate(paths):
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img = ImageOps.pad(
                    img, (224, 224),
                    method=Image.Resampling.LANCZOS,
                    color=(255, 255, 255)
                )
                img.save(destination / f"{label}_{i:05d}.jpg",
                         quality=95)

        print(f"{split}: {len(paths)}")

print("\nPreprocessing completed!")