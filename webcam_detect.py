import cv2
from ultralytics import YOLO

# Pre-trained YOLOv8 model load
model = YOLO("yolov8n.pt")

# Webcam start
cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break
    
    # Object Detection
    results = model(frame)

    # Draw bounding boxes and labels
    annotated_frame = results[0].plot()

    # Show output
    cv2.imshow("Real-Time Object Detection", annotated_frame)

    # Press ESC to exit
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()