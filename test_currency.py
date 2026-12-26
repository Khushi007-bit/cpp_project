from ultralytics import YOLO

model = YOLO("runs/detect/train-3/weights/best.pt")

results = model.predict(
    source="test_image/note.jpeg",
    conf=0.25,
    save=True,
    project="runs/predict",
    name="currency_test"
)

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0]) * 100
        note = model.names[class_id]

        print(f"Currency: Rs. {note}")
        print(f"Confidence: {confidence:.2f}%")