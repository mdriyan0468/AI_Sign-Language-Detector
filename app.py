import math
import os
import threading
import time
import urllib.request

import cv2
import mediapipe as mp


try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False


CAMERA_INDEX = 0
MAX_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.70
MIN_TRACKING_CONFIDENCE = 0.70

STABLE_FRAMES = 8
COOLDOWN_SECONDS = 0.75

MODEL_FILENAME = "hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILENAME)
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

USE_LEGACY_SOLUTIONS = hasattr(mp, "solutions")
if not USE_LEGACY_SOLUTIONS:
    from mediapipe.tasks.python import vision

    HAND_CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS
    mp_draw = vision.drawing_utils
else:
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils


def ensure_model(model_path=MODEL_PATH):
    """Download the MediaPipe hand landmarker model if not already present."""
    if os.path.exists(model_path):
        return model_path

    print(f"Downloading {MODEL_FILENAME} to {model_path}...")
    urllib.request.urlretrieve(MODEL_URL, model_path)
    print("Download complete.")
    return model_path


def create_landmarker():
    """Create a MediaPipe hand detector compatible with the installed version."""
    if USE_LEGACY_SOLUTIONS:
        return mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )

    model_path = ensure_model()
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    return vision.HandLandmarker.create_from_options(options)


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def angle(a, b, c):
    """Angle ABC in degrees."""
    ab = (a.x - b.x, a.y - b.y, a.z - b.z)
    cb = (c.x - b.x, c.y - b.y, c.z - b.z)

    dot = sum(x * y for x, y in zip(ab, cb))
    mag1 = math.sqrt(sum(x * x for x in ab))
    mag2 = math.sqrt(sum(x * x for x in cb))

    if mag1 == 0 or mag2 == 0:
        return 180.0

    value = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(value))


def finger_extended(lm, tip, pip):
    return lm[tip].y < lm[pip].y


def get_features(hand_landmarks, hand_label):
    lm = hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks

    thumb = (lm[4].x < lm[3].x) if hand_label == "Right" else (lm[4].x > lm[3].x)
    index = finger_extended(lm, 8, 6)
    middle = finger_extended(lm, 12, 10)
    ring = finger_extended(lm, 16, 14)
    pinky = finger_extended(lm, 20, 18)

    palm = max(dist(lm[0], lm[9]), 0.001)

    return {
        "lm": lm,
        "fingers": (thumb, index, middle, ring, pinky),
        "count": sum([index, middle, ring, pinky]),
        "ti": dist(lm[4], lm[8]) / palm,
        "tm": dist(lm[4], lm[12]) / palm,
        "ip": dist(lm[8], lm[20]) / palm,
        "index_middle": dist(lm[8], lm[12]) / palm,
        "wrist_index": dist(lm[0], lm[8]) / palm,
        "index_angle": angle(lm[5], lm[6], lm[8]),
        "middle_angle": angle(lm[9], lm[10], lm[12]),
    }


def classify_letter(f):
    lm = f["lm"]
    thumb, index, middle, ring, pinky = f["fingers"]
    count = f["count"]
    ti = f["ti"]
    tm = f["tm"]
    im = f["index_middle"]

    if count == 0:
        if ti < 0.30:
            return "O"
        if lm[4].y < lm[3].y and abs(lm[4].x - lm[8].x) < 0.20:
            return "A"
        if lm[4].y > lm[8].y and lm[4].y > lm[12].y:
            return "S"
        return "E"

    if index and not middle and not ring and not pinky:
        if thumb:
            return "F" if ti < 0.35 else "L"
        return "D"

    if not index and middle and ring and pinky and ti < 0.35:
        return "F"

    if index and middle and not ring and not pinky:
        return "U" if im < 0.35 else "V"

    if index and middle and ring and not pinky:
        if thumb and tm < 0.65:
            return "K"
        return "W" if not thumb else "R"

    if count == 4:
        return "B"

    if pinky and not index and not middle and not ring:
        return "Y" if thumb else "I"

    if index and pinky and not middle and not ring:
        return "Y" if thumb else "H"

    if thumb and middle and not index and not ring and not pinky:
        return "K"

    if count == 1:
        return "I"
    if count == 2:
        return "V"
    if count == 3:
        return "W"

    return "?"


class WordBuilder:
    def __init__(self):
        self.text = ""
        self.candidate = ""
        self.stable_count = 0
        self.last_added = ""
        self.last_added_time = 0.0

    def update(self, letter):
        if not letter or letter == "?":
            self.candidate = ""
            self.stable_count = 0
            return False

        if letter == self.candidate:
            self.stable_count += 1
        else:
            self.candidate = letter
            self.stable_count = 1

        now = time.time()

        if self.stable_count >= STABLE_FRAMES:
            cooldown_elapsed = (now - self.last_added_time) >= COOLDOWN_SECONDS
            if letter != self.last_added or cooldown_elapsed:
                self.text += letter
                self.last_added = letter
                self.last_added_time = now
                self.stable_count = 0
                return True

        return False

    def add_space(self):
        if self.text and not self.text.endswith(" "):
            self.text += " "
        self.reset_detection()

    def backspace(self):
        self.text = self.text[:-1]
        self.reset_detection()

    def clear(self):
        self.text = ""
        self.reset_detection()

    def reset_detection(self):
        self.candidate = ""
        self.stable_count = 0
        self.last_added = ""
        self.last_added_time = 0.0


def draw_panel(frame, letter, builder, confidence_hint, fps):
    h, w = frame.shape[:2]

    cv2.rectangle(frame, (10, 10), (w - 10, 155), (25, 25, 25), -1)

    cv2.putText(frame, "AI SIGN LANGUAGE DETECTOR", (25, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.putText(frame, f"Detected: {letter}", (25, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.putText(frame,
                f"Stable: {builder.stable_count}/{STABLE_FRAMES}  FPS: {fps:.1f}",
                (25, 112),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)

    cv2.putText(frame, confidence_hint, (25, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.rectangle(frame, (10, h - 120), (w - 10, h - 15), (25, 25, 25), -1)
    shown = builder.text[-35:] if builder.text else "..."
    cv2.putText(frame, "TEXT:", (25, h - 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    cv2.putText(frame, shown, (25, h - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    controls = "SPACE: word gap | BACKSPACE: delete | C: clear | S: speak | ESC: exit"
    cv2.putText(frame, controls, (15, h - 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)


def speak(text):
    if not TTS_AVAILABLE or not text.strip():
        return

    def _run():
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except Exception as exc:
            print(f"TTS error: {exc}")

    threading.Thread(target=_run, daemon=True).start()


def detect_hand(landmarker, rgb, last_timestamp_ms):
    """Run hand detection across legacy Solutions and Tasks APIs."""
    if USE_LEGACY_SOLUTIONS:
        results = landmarker.process(rgb)
        if not results.multi_hand_landmarks:
            return None, "Right", last_timestamp_ms

        handedness = "Right"
        if results.multi_handedness:
            handedness = results.multi_handedness[0].classification[0].label
        return results.multi_hand_landmarks[0], handedness, last_timestamp_ms

    timestamp_ms = max(last_timestamp_ms + 1, int(time.monotonic() * 1000))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = landmarker.detect_for_video(mp_image, timestamp_ms)
    if not results.hand_landmarks:
        return None, "Right", timestamp_ms

    handedness = "Right"
    if results.handedness and results.handedness[0]:
        category = results.handedness[0][0]
        handedness = category.category_name or category.display_name or "Right"
    return results.hand_landmarks[0], handedness, timestamp_ms


def draw_hand(frame, hand_landmarks):
    connections = mp_hands.HAND_CONNECTIONS if USE_LEGACY_SOLUTIONS else HAND_CONNECTIONS
    landmark_spec = mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3)
    connection_spec = mp_draw.DrawingSpec(color=(255, 255, 255), thickness=2)
    mp_draw.draw_landmarks(
        frame,
        hand_landmarks,
        connections,
        landmark_spec,
        connection_spec,
    )


def main():
    try:
        landmarker = create_landmarker()
    except Exception as exc:
        print(f"ERROR: Could not initialize hand landmarker: {exc}")
        if not USE_LEGACY_SOLUTIONS and not os.path.exists(MODEL_PATH):
            print(f"Download the model manually to {MODEL_PATH} from:\n{MODEL_URL}")
        return

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        landmarker.close()
        return

    builder = WordBuilder()
    previous_time = time.time()
    last_timestamp_ms = 0

    print("=" * 60)
    print("AI SIGN LANGUAGE DETECTOR")
    print("Controls:")
    print("  SPACE      Add space between words")
    print("  BACKSPACE  Delete last character")
    print("  C          Clear all text")
    print("  S          Speak detected text")
    print("  ESC        Exit")
    print("=" * 60)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand_landmarks, handedness, last_timestamp_ms = detect_hand(
                landmarker, rgb, last_timestamp_ms
            )

            detected = "?"
            hint = "Show one hand clearly to the camera"

            if hand_landmarks is not None:
                draw_hand(frame, hand_landmarks)
                features = get_features(hand_landmarks, handedness)
                detected = classify_letter(features)
                builder.update(detected)
                hint = f"Hand: {handedness} | Hold sign steady to add it"

            now = time.time()
            fps = 1.0 / max(now - previous_time, 0.0001)
            previous_time = now

            draw_panel(frame, detected, builder, hint, fps)

            cv2.imshow("AI Sign Language Detector - A-Z Word Builder", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:
                break
            elif key == ord(" "):
                builder.add_space()
            elif key in (8, 127):
                builder.backspace()
            elif key in (ord("c"), ord("C")):
                builder.clear()
            elif key in (ord("s"), ord("S")):
                speak(builder.text)

    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
