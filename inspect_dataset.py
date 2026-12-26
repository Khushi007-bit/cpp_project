from pathlib import Path
from PIL import Image, ImageDraw

base = Path("fake_note_dataset/archive (10)/data/data")

folders = [
    ("real", "10"),
    ("fake", "10"),
    ("fake", "500")
]

extensions = {".jpg", ".jpeg", ".png", ".webp"}

sheet = Image.new("RGB", (900, 900), "white")
draw = ImageDraw.Draw(sheet)

for row, (category, denomination) in enumerate(folders):
    folder = base / category / denomination

    files = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )

    for col in range(min(4, len(files))):
        index = round(col * (len(files) - 1) / 3)
        path = files[index]

        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                img.thumbnail((210, 230))

                x = col * 225
                y = row * 300

                sheet.paste(img, (x, y))
                draw.text(
                    (x + 5, y + 235),
                    f"{category}/{denomination} #{index}",
                    fill="black"
                )
        except Exception as e:
            print(path, e)

sheet.save("dataset_preview.jpg")
print("Preview created successfully!")