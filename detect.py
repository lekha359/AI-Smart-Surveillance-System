import cv2
from ultralytics import YOLO
import time
import winsound

# Load YOLO model
model = YOLO("yolov8n.pt")

# Start camera
cap = cv2.VideoCapture(0)

# Set HD resolution
cap.set(3, 1280)
cap.set(4, 720)

if not cap.isOpened():
    print("Camera not opening")
    exit()

# Create FULL SCREEN window
cv2.namedWindow("AI Surveillance", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("AI Surveillance", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# Line position
line_y = 350

# Counters
in_count = 0
out_count = 0

# Tracking
track_history = {}
last_seen = {}

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame error")
        break

    # Get frame size dynamically
    h, w, _ = frame.shape

    # Time
    current_time = time.strftime("%H:%M:%S")

    # YOLO tracking
    results = model.track(frame, persist=True)

    # Draw entry/exit line (FULL WIDTH)
    cv2.line(frame, (0, line_y), (w, line_y), (255, 0, 0), 3)

    people = []
    suspicious_ids = set()

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()

        # -------- COLLECT PEOPLE --------
        for box, track_id, cls in zip(boxes, ids, classes):

            if int(cls) != 0:
                continue

            x1, y1, x2, y2 = map(int, box)

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            people.append((track_id, cx, cy))

            # -------- IN / OUT COUNT --------
            if track_id not in track_history:
                track_history[track_id] = cy

            prev_cy = track_history[track_id]

            if prev_cy < line_y and cy >= line_y:
                in_count += 1
            elif prev_cy > line_y and cy <= line_y:
                out_count += 1

            track_history[track_id] = cy

            # Save last seen
            last_seen[track_id] = (cx, cy)

        # -------- SUSPICIOUS DETECTION --------
        for i in range(len(people)):
            for j in range(i + 1, len(people)):

                id1, x1, y1 = people[i]
                id2, x2, y2 = people[j]

                distance = ((x1 - x2)**2 + (y1 - y2)**2) ** 0.5

                if distance < 80:
                    suspicious_ids.add(id1)
                    suspicious_ids.add(id2)

        # -------- DRAW BOXES --------
        for box, track_id, cls in zip(boxes, ids, classes):

            if int(cls) != 0:
                continue

            x1, y1, x2, y2 = map(int, box)

            # RED if suspicious, else GREEN
            if track_id in suspicious_ids:
                color = (0, 0, 255)
            else:
                color = (0, 255, 0)

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            cv2.putText(frame, f"ID {int(track_id)}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 0), 2)

    # -------- ALERT SYSTEM --------
    if len(suspicious_ids) > 0:
        cv2.putText(frame, "ALERT: Suspicious Activity!",
                    (w//4, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 0, 255), 4)

        # Sound alert
        for _ in range(2):
            winsound.Beep(1200, 200)
            winsound.Beep(800, 200)

        # Last seen display
        for pid in suspicious_ids:
            if pid in last_seen:
                x, y = last_seen[pid]
                cv2.putText(frame, f"Last seen ID {int(pid)}",
                            (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 0), 2)

    # -------- DISPLAY INFO --------
    cv2.putText(frame, f"IN: {in_count}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    cv2.putText(frame, f"OUT: {out_count}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    total_inside = in_count - out_count
    cv2.putText(frame, f"Inside: {total_inside}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3)

    # Title
    cv2.putText(frame, "SMART AI SURVEILLANCE SYSTEM",
                (w//2 - 300, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 255), 2)

    # Time (top-right)
    cv2.putText(frame, current_time,
                (w - 150, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)

    # Footer
    cv2.putText(frame, "HACKZEN 2026",
                (w//2 - 100, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (200, 200, 200), 2)

    cv2.imshow("AI Surveillance", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()