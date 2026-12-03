"""The webcam side: watch your hand with Google's free MediaPipe models.

MediaPipe's "gesture recognizer" is a small neural network (about 8 MB) that
finds a hand in each camera frame, marks 21 points on it (fingertips,
knuckles, wrist), and names common shapes like Open_Palm, Closed_Fist and
Pointing_Up. It runs on the CPU, offline. The model file is downloaded once
into data/models/.

Privacy: frames stay in memory and are never saved or sent anywhere.
"""

import os
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import Any

import httpx

from jarvis.gestures.logic import GestureInterpreter, Hand

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/1/gesture_recognizer.task"
)
FRAMES_PER_SECOND = 15  # plenty for gestures, and light on the CPU
INSTALL_HINT = (
    "Gesture control needs two extra libraries. Install them once with:\n  uv sync --extra gestures"
)

OnAction = Callable[[str], None]

# Landmark numbers MediaPipe uses for the points we need.
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_KNUCKLE = 0, 4, 8, 9


def ensure_model(folder: Path) -> Path:
    """Download the gesture model the first time."""
    path = folder / "gesture_recognizer.task"
    if not path.exists():
        print("Downloading the hand gesture model (8 MB, only once)...")
        folder.mkdir(parents=True, exist_ok=True)
        response = httpx.get(MODEL_URL, timeout=60, follow_redirects=True)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def _distance(a: Any, b: Any) -> float:
    return float(((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5)


def hand_from_result(result: Any) -> Hand | None:
    """Turn MediaPipe's answer for one frame into our simple Hand (or None)."""
    if not result.hand_landmarks:
        return None
    points = result.hand_landmarks[0]
    gesture = result.gestures[0][0].category_name if result.gestures else "None"
    size = _distance(points[WRIST], points[MIDDLE_KNUCKLE]) or 1.0
    palm = points[MIDDLE_KNUCKLE]
    return Hand(
        gesture=gesture or "None",
        x=float(palm.x),
        y=float(palm.y),
        pinch=_distance(points[THUMB_TIP], points[INDEX_TIP]) / size,
    )


def watch_hands(
    on_action: OnAction,
    model_folder: Path,
    stop: Event | None = None,
    camera_index: int = 0,
    show: bool = False,
) -> None:
    """Watch the webcam until `stop` is set (or Ctrl+C / Esc in the preview window)."""
    # Ask MediaPipe's C++ side to keep its startup INFO chatter to itself.
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError:
        print(INSTALL_HINT)
        return

    stop = stop or Event()
    options = vision.GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model(model_folder))),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    camera = (
        cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if _is_windows()
        else cv2.VideoCapture(camera_index)
    )
    if not camera.isOpened():
        print("(gestures: couldn't open the webcam. Is another app using it?)")
        return
    brain = GestureInterpreter()
    started = time.monotonic()
    print(
        "(gestures on: wave = wake, pinch + move = volume, "
        "point + swipe = next/previous, fist = pause)"
    )
    try:
        with vision.GestureRecognizer.create_from_options(options) as recognizer:
            while not stop.is_set():
                ok, frame = camera.read()
                if not ok:
                    time.sleep(0.1)
                    continue
                frame = cv2.flip(frame, 1)  # mirror, like a selfie
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                now = time.monotonic() - started
                result = recognizer.recognize_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(now * 1000)
                )
                hand = hand_from_result(result)
                action = brain.feed(hand, now)
                if action:
                    on_action(action)
                if show and _preview(cv2, frame, hand, action):
                    break
                time.sleep(max(0.0, 1 / FRAMES_PER_SECOND - (time.monotonic() - started - now)))
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        if show:
            cv2.destroyAllWindows()


def _is_windows() -> bool:
    import sys

    return sys.platform == "win32"


def _preview(cv2: Any, frame: Any, hand: Hand | None, action: str | None) -> bool:
    """Show the camera with what Jarvis sees. Returns True when Esc is pressed."""
    height, width = frame.shape[:2]
    if hand:
        centre = (int(hand.x * width), int(hand.y * height))
        cv2.circle(frame, centre, 12, (255, 200, 0), 2)
        label = f"{hand.gesture}  pinch {hand.pinch:.2f}"
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
    if action:
        cv2.putText(frame, action, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.imshow("Jarvis gestures (Esc to close)", frame)
    return bool(cv2.waitKey(1) & 0xFF == 27)
