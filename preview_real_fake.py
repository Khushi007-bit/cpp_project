from pathlib import Path
import cv2

base = Path("fake_note_dataset/archive (10)/data/data")
import random
for label in ["real", "fake"]:
    files = sorted(
        p for p in (base / label).rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    )

    for file in random.sample(files, min(12, len(files))):
        img = cv2.imread(str(file))
        if img is None:
            continue

        img = cv2.resize(img, (600, 350))
        cv2.putText(img, f"{label}: {file.name[:45]}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 255), 1)

        cv2.imshow("Dataset Preview", img)
        key = cv2.waitKey(0)
        if key == 27:
            cv2.destroyAllWindows()
            raise SystemExit

cv2.destroyAllWindows()