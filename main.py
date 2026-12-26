from ultralytics import YOLO
import cv2
from playsound import playsound
from twilio.rest import Client
import threading
import os

# ---------------- Twilio Config ----------------
def require_env(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


ACCOUNT_SID = require_env("TWILIO_ACCOUNT_SID")
AUTH_TOKEN = require_env("TWILIO_AUTH_TOKEN")
TWILIO_PHONE = require_env("TWILIO_PHONE")
TO_PHONE = require_env("TWILIO_TO_PHONE")

client = Client(ACCOUNT_SID, AUTH_TOKEN)

# ---------------- Load YOLO Model ----------------
model = YOLO(r"C:\Users\admin\Music\elephant\yolo\best.pt")

# ---------------- Play Sound Function ----------------
def play_bee_sound():
    playsound("bee_sound.mp3")

# ---------------- Make Call Function ----------------
def make_call():
    call = client.calls.create(
        twiml='<Response><Say>Alert! Elephant detected near your area.</Say></Response>',
        from_=TWILIO_PHONE,
        to=TO_PHONE
    )
    print("Call sent:", call.sid)

# ---------------- Webcam ----------------
cap = cv2.VideoCapture(0)

alert_triggered = False  # avoid repeated alerts

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated_frame = results[0].plot()

    # Check detections
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]

        if label.lower() == "elephant":
            cv2.putText(annotated_frame, "ELEPHANT DETECTED!", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            if not alert_triggered:
                alert_triggered = True

                # Play bee sound (threaded so video doesn't freeze)
                threading.Thread(target=play_bee_sound).start()

                # Send call alert
                threading.Thread(target=make_call).start()

    cv2.imshow("YOLO Elephant Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()