import cv2
from ultralytics import YOLO
import time
import winsound

# Load model
model = YOLO("yolov8n.pt")

# Camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not opening")
    exit()

# Line position
line_y = 250

# Counters
in_count = 0
out_count = 0

# Tracking memory
track_history = {}
last_seen = {}

# Siren state (IMPORTANT to avoid repeat triggering)
alarm_on = False

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame error")
        break

    frame = cv2.resize(frame, (640, 480))

    current_time = time.strftime("%H:%M:%S")

    # YOLO tracking
    results = model.track(frame, persist=True)

    # Draw line
    cv2.line(frame, (0, line_y), (640, line_y), (255, 0, 0), 3)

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

            # IN / OUT
            if track_id not in track_history:
                track_history[track_id] = cy

            prev_cy = track_history[track_id]

            if prev_cy < line_y and cy >= line_y:
                in_count += 1
            elif prev_cy > line_y and cy <= line_y:
                out_count += 1

            track_history[track_id] = cy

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

            # RED for suspicious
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
                    (60, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 4)

        # START SIREN ONLY ONCE
        if not alarm_on:
            winsound.PlaySound("alarm.wav",
                               winsound.SND_ASYNC | winsound.SND_LOOP)
            alarm_on = True

        # LAST SEEN
        for pid in suspicious_ids:
            if pid in last_seen:
                x, y = last_seen[pid]
                cv2.putText(frame, f"Last seen ID {int(pid)}",
                            (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 0), 2)

    else:
        # STOP SIREN WHEN SAFE
        if alarm_on:
            winsound.PlaySound(None, winsound.SND_PURGE)
            alarm_on = False

    # -------- DISPLAY --------
    cv2.putText(frame, f"IN: {in_count}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    cv2.putText(frame, f"OUT: {out_count}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    total_inside = in_count - out_count
    cv2.putText(frame, f"Inside: {total_inside}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3)

    cv2.putText(frame, "Smart Surveillance System",
                (100, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)

    cv2.putText(frame, current_time, (500, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)

    cv2.imshow("AI Surveillance", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()