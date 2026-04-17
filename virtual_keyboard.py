"""
AI Virtual Keyboard - Fixed Version
------------------------------------
- Webcam feed shows BEHIND the keyboard (like the reference image)
- Hand skeleton drawn on the live feed
- Pinch to type
- Press ESC to quit

Install:
    pip install opencv-python mediapipe==0.10.9 numpy
"""

import cv2
import numpy as np
import time
import urllib.request
import os
import sys

# ── Try old API first, fall back to new Tasks API ────────────────────────────
USE_OLD_API = False
try:
    import mediapipe as mp
    hands_module = mp.solutions.hands
    draw_module  = mp.solutions.drawing_utils
    detector_old = hands_module.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.65,
    )
    USE_OLD_API = True
    print("Using MediaPipe classic API (solutions.hands)")
except AttributeError:
    import mediapipe as mp
    print("Falling back to MediaPipe Tasks API...")

if not USE_OLD_API:
    MODEL_PATH = "hand_landmarker.task"
    MODEL_URL  = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmarker model (~25 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        num_hands=1,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.65,
        min_tracking_confidence=0.65,
    )
    detector_new = mp_vision.HandLandmarker.create_from_options(options)

# MediaPipe hand connection pairs (for new API skeleton drawing)
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

# ── Keyboard layout ───────────────────────────────────────────────────────────
ROWS = [
    ["Q","W","E","R","T","Y","U","I","O","P"],
    ["A","S","D","F","G","H","J","K","L",";"],
    ["Z","X","C","V","B","N","M",",",".","/"],
    ["SPACE"],
]

KEY_W    = 62
KEY_H    = 58
KEY_PAD  = 5
START_X  = 20
START_Y  = 60
PINCH_THRESH = 38
COOLDOWN     = 0.35

# ── Build key rects ───────────────────────────────────────────────────────────
def build_keys():
    keys = []
    total_w = len(ROWS[0]) * (KEY_W + KEY_PAD) - KEY_PAD  # full row width

    for row_idx, row in enumerate(ROWS):
        y = START_Y + row_idx * (KEY_H + KEY_PAD)

        if row == ["SPACE"]:
            keys.append({"label": "SPACE", "display": "Space", "rect": (START_X, y, total_w, KEY_H)})
        else:
            for col_idx, label in enumerate(row):
                x = START_X + col_idx * (KEY_W + KEY_PAD)
                keys.append({"label": label, "display": label, "rect": (x, y, KEY_W, KEY_H)})
    return keys

KEYS = build_keys()

# ── Draw keyboard as transparent overlay ON the frame ─────────────────────────
def draw_keyboard(frame, hover_label, pressed_label):
    overlay = frame.copy()

    for key in KEYS:
        lbl = key["label"]
        x, y, w, h = key["rect"]

        if lbl == pressed_label:
            bg = (30, 200, 80)    # green when pressed
            border = (100, 255, 150)
        elif lbl == hover_label:
            bg = (200, 120, 0)    # orange-blue hover
            border = (0, 200, 255)
        elif lbl == "BACK":
            bg = (60, 30, 30)
            border = (120, 80, 80)
        else:
            bg = (20, 20, 20)     # dark semi-transparent
            border = (140, 140, 140)

        cv2.rectangle(overlay, (x, y), (x+w, y+h), bg, -1)
        cv2.rectangle(overlay, (x, y), (x+w, y+h), border, 2)

    # Blend keyboard overlay onto real webcam frame
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Draw key labels on top (after blend so text is crisp)
    for key in KEYS:
        txt = key["display"]
        x, y, w, h = key["rect"]
        fs = 0.52 if len(txt) > 1 else 0.65
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, fs, 1)
        tx = x + (w - tw) // 2
        ty = y + (h + th) // 2
        cv2.putText(frame, txt, (tx, ty),
                    cv2.FONT_HERSHEY_DUPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)

def point_in_rect(px, py, rect):
    x, y, w, h = rect
    return x <= px <= x+w and y <= py <= y+h

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Check camera index.")
        sys.exit(1)

    typed_text  = ""
    last_press  = 0.0
    pressed_lbl = None
    pressed_end = 0.0

    print("Virtual Keyboard running! Pinch to type. ESC to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read from webcam.")
            break

        frame = cv2.flip(frame, 1)    # mirror so it feels natural
        H, W  = frame.shape[:2]

        hover_key  = None
        finger_tip = None
        pinch_dist = None

        # ── Hand detection ────────────────────────────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if USE_OLD_API:
            result = detector_old.process(rgb)
            if result.multi_hand_landmarks:
                lms = result.multi_hand_landmarks[0].landmark
                # Draw skeleton
                if USE_OLD_API:
                    draw_module.draw_landmarks(
                        frame,
                        result.multi_hand_landmarks[0],
                        hands_module.HAND_CONNECTIONS,
                        draw_module.DrawingSpec(color=(0,255,180), thickness=2, circle_radius=4),
                        draw_module.DrawingSpec(color=(0,180,120), thickness=2),
                    )
                ix = int(lms[8].x  * W);  iy = int(lms[8].y  * H)
                mx = int(lms[12].x * W);  my = int(lms[12].y * H)
                finger_tip = (ix, iy)
                pinch_dist = np.hypot(ix - mx, iy - my)
                cv2.line(frame, (ix, iy), (mx, my), (0, 200, 255), 2)
                for key in KEYS:
                    if point_in_rect(ix, iy, key["rect"]):
                        hover_key = key["label"]
                        break
        else:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector_new.detect(mp_img)
            if result.hand_landmarks:
                lms = result.hand_landmarks[0]
                pts = [(int(lm.x * W), int(lm.y * H)) for lm in lms]
                for a, b in CONNECTIONS:
                    cv2.line(frame, pts[a], pts[b], (0, 255, 180), 2)
                for pt in pts:
                    cv2.circle(frame, pt, 4, (0, 255, 200), -1)
                ix, iy = pts[8]
                mx, my = pts[12]
                finger_tip = (ix, iy)
                pinch_dist = np.hypot(ix - mx, iy - my)
                cv2.line(frame, (ix, iy), (mx, my), (0, 200, 255), 2)
                for key in KEYS:
                    if point_in_rect(ix, iy, key["rect"]):
                        hover_key = key["label"]
                        break

        # ── Reset pressed flash ───────────────────────────────────────────────
        now = time.time()
        if now > pressed_end:
            pressed_lbl = None

        # ── Draw keyboard OVER the real webcam frame ──────────────────────────
        draw_keyboard(frame, hover_key, pressed_lbl)

        # ── Pinch → keypress ──────────────────────────────────────────────────
        if (hover_key and pinch_dist is not None
                and pinch_dist < PINCH_THRESH
                and now - last_press > COOLDOWN):
            last_press  = now
            pressed_lbl = hover_key
            pressed_end = now + 0.3

            if hover_key == "SPACE":
                typed_text += " "
            elif hover_key == "BACK":
                typed_text = typed_text[:-1]
            else:
                typed_text += hover_key
            print(f"Key: {hover_key!r}  →  {typed_text!r}")

        # ── Typed text bar ────────────────────────────────────────────────────
        bar_y = START_Y + len(ROWS) * (KEY_H + KEY_PAD) + 12
        bar_w = len(ROWS[0]) * (KEY_W + KEY_PAD) - KEY_PAD
        cv2.rectangle(frame, (START_X, bar_y), (START_X + bar_w, bar_y + 48), (10,10,10), -1)
        cv2.rectangle(frame, (START_X, bar_y), (START_X + bar_w, bar_y + 48), (80,80,80), 1)
        disp = typed_text[-55:] if len(typed_text) > 55 else typed_text
        cv2.putText(frame, disp + "|", (START_X + 8, bar_y + 32),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 255, 180), 1, cv2.LINE_AA)

        # ── Finger cursor dot ─────────────────────────────────────────────────
        if finger_tip:
            is_pinching = pinch_dist is not None and pinch_dist < PINCH_THRESH
            dot_color = (0, 220, 80) if is_pinching else (0, 255, 200)
            cv2.circle(frame, finger_tip, 14, dot_color, 3)
            if is_pinching:
                cv2.circle(frame, finger_tip, 6, (0, 255, 100), -1)

        # ── HUD top-right ─────────────────────────────────────────────────────
        hud = f"Pinch dist: {int(pinch_dist)}px" if pinch_dist else "No hand detected"
        cv2.putText(frame, hud, (W - 280, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 220, 80) if (pinch_dist and pinch_dist < PINCH_THRESH) else (180,180,180),
                    1, cv2.LINE_AA)
        cv2.putText(frame, "Virtual Keyboard  |  Pinch to type  |  ESC to quit",
                    (START_X, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200,200,200), 1, cv2.LINE_AA)

        cv2.imshow("Virtual Keyboard", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:   # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nFinal typed text: {typed_text!r}")

if __name__ == "__main__":
    main()
