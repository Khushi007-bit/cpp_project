import cv2
from ultralytics import YOLO

# Load the trained currency model
model = YOLO("runs/detect/train-3/weights/best.pt")

# Open laptop camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera could not be opened.")
    raise SystemExit

print("Camera started. Press Q to exit.")

try:
    while True:
        # Read one frame from the camera
        success, frame = camera.read()

        if not success:
            print("Could not read camera frame.")
            break

        # Detect currency in the current frame
        results = model.predict(
            source=frame,
            conf=0.25,
            verbose=False
        )

        # Draw boxes and labels
        output = results[0].plot()

        # Display live detection
        cv2.imshow("CoinSense AI - Live Detection", output)

        # Press Q to close
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()