from ultralytics import YOLO

# Load trained model
model = YOLO("runs/detect/train-3/weights/best.pt")

# Evaluate on validation dataset
metrics = model.val(
    data="Indian Currency.v1i.yolov11/data.yaml",
    split="val"
)

print("\n----- MODEL EVALUATION -----")

print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)