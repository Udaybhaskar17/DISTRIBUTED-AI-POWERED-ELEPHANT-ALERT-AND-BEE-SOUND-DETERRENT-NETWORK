

import cv2
import threading
import time
import argparse
import os

from flask import Flask, Response, jsonify, request, send_file
from flask_cors import CORS
from ultralytics import YOLO
from twilio.rest import Client

# ─────────────────────────────────────────────
#  CONFIG  — update these values
# ─────────────────────────────────────────────

def require_env(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


ACCOUNT_SID          = require_env("TWILIO_ACCOUNT_SID")
AUTH_TOKEN           = require_env("TWILIO_AUTH_TOKEN")
TWILIO_PHONE         = require_env("TWILIO_PHONE")
TO_PHONE             = require_env("TWILIO_TO_PHONE")
MODEL_PATH           = r"C:\Users\admin\Music\elephant\yolo\best.pt"
BEE_SOUND            = "bee_sound.mp3"
ALERT_COOLDOWN_SEC   = 30      # seconds between alerts
CONFIDENCE_THRESHOLD = 0.45    # min detection confidence (0–1)

# ─────────────────────────────────────────────
#  FLASK APP
# ─────────────────────────────────────────────

# static_folder='.' lets Flask serve HTML files in the same directory
app = Flask(__name__, static_folder='.')
CORS(app)   # allow cross-origin requests (for file:// opened pages)

# ─────────────────────────────────────────────
#  SHARED STATE  (thread-safe)
# ─────────────────────────────────────────────

class State:
    def __init__(self):
        self.lock              = threading.Lock()
        self.frame_jpeg        = None    # latest annotated frame as JPEG bytes
        self.elephant_detected = False
        self.confidence        = 0.0
        self.frames_processed  = 0
        self.detections_total  = 0
        self.alerts_total      = 0
        self.alert_cooldown    = False
        self.last_alert_time   = 0.0
        self.running           = False
        self.bee_playing       = False

state = State()

# ─────────────────────────────────────────────
#  TWILIO
# ─────────────────────────────────────────────

twilio = Client(ACCOUNT_SID, AUTH_TOKEN)

def make_call():
    try:
        call = twilio.calls.create(
            twiml='<Response><Say voice="alice">Warning! An elephant has been detected near your area by the automated surveillance system. Please take necessary precautions immediately.</Say></Response>',
            from_=TWILIO_PHONE,
            to=TO_PHONE
        )
        print(f"[TWILIO] Call placed — SID: {call.sid}")
        with state.lock:
            state.alerts_total += 1
    except Exception as e:
        print(f"[TWILIO] Call failed: {e}")

# ─────────────────────────────────────────────
#  BEE SOUND
# ─────────────────────────────────────────────

def play_bee_sound():
    if state.bee_playing:
        return
    state.bee_playing = True
    try:
        try:
            import pygame
            pygame.mixer.init()
            pygame.mixer.music.load(BEE_SOUND)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
        except ImportError:
            from playsound import playsound
            playsound(BEE_SOUND)
        print("[SOUND] Bee deterrent played")
    except Exception as e:
        print(f"[SOUND] Playback error: {e}")
    finally:
        state.bee_playing = False

# ─────────────────────────────────────────────
#  ALERT DISPATCH  (runs bee sound + call in parallel)
# ─────────────────────────────────────────────

def dispatch_alerts():
    now = time.time()
    with state.lock:
        if state.alert_cooldown:
            return
        if now - state.last_alert_time < ALERT_COOLDOWN_SEC:
            return
        state.alert_cooldown   = True
        state.last_alert_time  = now

    print("[ALERT] Elephant confirmed — dispatching bee sound + Twilio call")
    threading.Thread(target=play_bee_sound, daemon=True).start()
    threading.Thread(target=make_call,      daemon=True).start()

    def reset():
        time.sleep(ALERT_COOLDOWN_SEC)
        with state.lock:
            state.alert_cooldown = False
        print("[ALERT] Cooldown reset")

    threading.Thread(target=reset, daemon=True).start()

# ─────────────────────────────────────────────
#  YOLO DETECTION LOOP  (background thread)
# ─────────────────────────────────────────────

def detection_loop(source):
    print(f"[YOLO] Loading model: {MODEL_PATH}")
    try:
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"[YOLO] Model load failed: {e}")
        return

    print(f"[VIDEO] Opening source: {source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[VIDEO] Could not open: {source}")
        return

    state.running = True
    count = 0

    while state.running:
        ret, frame = cap.read()
        if not ret:
            if isinstance(source, str):
                # loop uploaded video
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                break

        count += 1
        with state.lock:
            state.frames_processed = count

        results = model(frame, verbose=False)
        annotated = results[0].plot()

        found = False
        best_conf = 0.0

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            label  = model.names[cls_id].lower()

            if label == "elephant" and conf >= CONFIDENCE_THRESHOLD:
                found = True
                if conf > best_conf:
                    best_conf = conf
                h, w = annotated.shape[:2]
                cv2.putText(annotated, f"ELEPHANT DETECTED  [{conf:.0%}]",
                            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (0, 0, 255), 3, cv2.LINE_AA)
                cv2.rectangle(annotated, (0, 0), (w-1, h-1), (0, 0, 255), 6)

        with state.lock:
            state.elephant_detected = found
            state.confidence = best_conf
            if found:
                state.detections_total += 1

        if found:
            dispatch_alerts()

        # HUD overlay
        h, w = annotated.shape[:2]
        now_str = time.strftime("%H:%M:%S")
        cv2.putText(annotated, now_str, (10, h-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (61, 220, 100), 1, cv2.LINE_AA)
        cv2.putText(annotated, f"FRAME:{count}", (w-140, h-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (61, 220, 100), 1, cv2.LINE_AA)
        cv2.putText(annotated, "YOLO v8 | DAEBSDN v2.1", (10, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (61, 220, 100), 1, cv2.LINE_AA)
        if best_conf > 0:
            cv2.putText(annotated, f"CONF:{best_conf:.0%}", (w-140, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 193, 7), 1, cv2.LINE_AA)

        # Encode to JPEG for MJPEG stream
        ok, jpeg = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            with state.lock:
                state.frame_jpeg = jpeg.tobytes()

        # No OpenCV popup window — video displays inside the browser dashboard only
        # via the MJPEG stream at /video_feed
        # Press Ctrl+C in terminal to stop the server

    cap.release()
    state.running = False
    print("[VIDEO] Detection loop ended")

# ─────────────────────────────────────────────
#  MJPEG GENERATOR
# ─────────────────────────────────────────────

def gen_frames():
    """Yield MJPEG frames — consumed by the <img src='/video_feed'> in the dashboard."""
    while True:
        with state.lock:
            frame = state.frame_jpeg
        if frame is None:
            time.sleep(0.05)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(1/30)    # ~30 fps

# ─────────────────────────────────────────────
#  FLASK ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def dashboard():
    """
    Serve the live dashboard HTML.
    The dashboard contains:  <img id="stream" src="/video_feed">
    That img tag is how the video appears INSIDE the page — no popup.
    """
    return send_file('live_dashboard.html')


@app.route('/project')
def project():
    """Serve the project overview page."""
    return send_file('project_overview.html')


@app.route('/video_feed')
def video_feed():
    """
    MJPEG streaming endpoint.
    The dashboard's <img src="/video_feed"> reads from here.
    Video displays inline in the browser — not in a separate window.
    """
    return Response(
        gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/status')
def status():
    """JSON status polled every second by the dashboard JS."""
    with state.lock:
        return jsonify({
            "elephant_detected":  state.elephant_detected,
            "confidence":         round(state.confidence * 100, 1),
            "frames_processed":   state.frames_processed,
            "detections_total":   state.detections_total,
            "alerts_total":       state.alerts_total,
            "running":            state.running,
            "alert_cooldown":     state.alert_cooldown,
        })


@app.route('/start_upload', methods=['POST'])
def start_upload():
    """Accept a video upload and start detection on it."""
    if 'video' not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files['video']
    os.makedirs('uploads', exist_ok=True)
    path = os.path.join('uploads', f.filename)
    f.save(path)
    state.running = False
    time.sleep(0.4)
    threading.Thread(target=detection_loop, args=(path,), daemon=True).start()
    return jsonify({"status": "started", "file": f.filename})


@app.route('/stop_detection')
def stop_detection():
    state.running = False
    return jsonify({"status": "stopped"})


@app.route('/health')
def health():
    return jsonify({"status": "ok", "version": "2.1"})


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DAEBSDN v2.1')
    parser.add_argument('--mode',   choices=['live','upload'], default='live')
    parser.add_argument('--video',  type=str,  default=None,  help='Path to video file (upload mode)')
    parser.add_argument('--camera', type=int,  default=0,     help='Camera index (live mode)')
    parser.add_argument('--port',   type=int,  default=5000,  help='Flask port')
    args = parser.parse_args()

    if args.mode == 'live':
        source = args.camera
        print(f"[INIT] Mode: LIVE WEBCAM (camera {source})")
    else:
        if not args.video:
            print("[ERROR] --video path required for upload mode"); exit(1)
        if not os.path.exists(args.video):
            print(f"[ERROR] File not found: {args.video}"); exit(1)
        source = args.video
        print(f"[INIT] Mode: VIDEO FILE ({source})")

    # Start detection in background thread
    threading.Thread(target=detection_loop, args=(source,), daemon=True).start()

    print(f"\n{'='*55}")
    print(f"  DAEBSDN v2.1 — Elephant Alert System")
    print(f"{'='*55}")
    print(f"  STEP 1 → Open project_overview.html in browser")
    print(f"           (or go to http://127.0.0.1:{args.port}/project)")
    print(f"  STEP 2 → Click 'Launch Live Dashboard'")
    print(f"           → http://127.0.0.1:{args.port}")
    print(f"  Video stream embedded inside dashboard page")
    print(f"  Stream endpoint: http://127.0.0.1:{args.port}/video_feed")
    print(f"  Status JSON:     http://127.0.0.1:{args.port}/status")
    print(f"{'='*55}\n")

    app.run(
        host='0.0.0.0',
        port=args.port,
        debug=False,
        threaded=True,
        use_reloader=False  # prevents detection loop from starting twice
    )
