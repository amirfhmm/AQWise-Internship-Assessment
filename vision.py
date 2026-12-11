import sys
from dataclasses import dataclass
from threading import Event, Thread
from time import monotonic, monotonic_ns

import cv2
from numpy import ndarray

from config import CAMERA_INDEX, DETECTOR_PATH
from utils import preprocess_landmarks


# Hand detection and drawing
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def create_detector():
    import mediapipe as mp

    if not DETECTOR_PATH.is_file():
        raise OSError("Hand Landmarker asset missing. See Setup in README.md.")

    asset = mp.tasks.BaseOptions(model_asset_buffer=DETECTOR_PATH.read_bytes())
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=asset,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def detect_landmarks(detector, rgb, timestamp_ms):
    import mediapipe as mp

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, timestamp_ms)
    if not result.hand_landmarks:
        return None

    hand = result.hand_landmarks[0]
    coordinates = tuple(axis for point in hand for axis in (point.x, point.y, point.z))
    try:
        preprocess_landmarks(coordinates)
    except ValueError:
        return None
    return coordinates


def draw_landmarks(rgb, coordinates):
    height, width = rgb.shape[:2]
    points = [
        (int(x * width), int(y * height))
        for x, y in zip(coordinates[0::3], coordinates[1::3])
    ]
    for start, end in HAND_CONNECTIONS:
        cv2.line(rgb, points[start], points[end], (12, 35, 43), 5, cv2.LINE_AA)
        cv2.line(rgb, points[start], points[end], (98, 242, 196), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(rgb, point, 5, (12, 35, 43), -1, cv2.LINE_AA)
        cv2.circle(rgb, point, 3, (235, 255, 248), -1, cv2.LINE_AA)


# Webcam worker
@dataclass
class Frame:
    rgb: ndarray | None
    coordinates: tuple | None
    timestamp: float
    last_hand_loss: float
    fps: float


def open_webcam():
    backends = (cv2.CAP_ANY,)
    if sys.platform == "win32":
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF)
    for backend in backends:
        camera = cv2.VideoCapture(CAMERA_INDEX, backend)
        if camera.isOpened():
            return camera
        camera.release()
    raise OSError("Webcam unavailable. Check its connection, permissions and access.")


class CameraStream:
    def __init__(self):
        self.latest = None
        self.error = None
        self.stopped = Event()
        self.worker = Thread(target=self._run, daemon=True)
        self.worker.start()

    def stop(self):
        self.stopped.set()

    def _run(self):
        try:
            with create_detector() as detector:
                if self.stopped.is_set():
                    return
                camera = open_webcam()
                try:
                    self._read_frames(camera, detector)
                finally:
                    camera.release()
        except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as error:
            self.error = str(error)

    def _read_frames(self, camera, detector):
        previous_frame = monotonic()
        last_good_frame = previous_frame
        last_hand_loss = 0.0
        fps = 0.0
        last_detector_time = -1

        while not self.stopped.is_set():
            success, bgr = camera.read()
            timestamp = monotonic()
            if not success or bgr is None or not bgr.size:
                last_hand_loss = timestamp
                self.latest = Frame(None, None, timestamp, last_hand_loss, 0.0)
                if timestamp - last_good_frame > 1.5:
                    raise OSError("Webcam feed stopped. Reconnect it and retry.")
                self.stopped.wait(0.05)
                continue

            last_good_frame = timestamp
            rgb = cv2.cvtColor(cv2.flip(bgr, 1), cv2.COLOR_BGR2RGB)
            detector_time = max(monotonic_ns() // 1_000_000, last_detector_time + 1)
            coordinates = detect_landmarks(detector, rgb, detector_time)
            last_detector_time = detector_time
            if coordinates is None:
                last_hand_loss = timestamp
            else:
                draw_landmarks(rgb, coordinates)

            measured_fps = 1.0 / max(timestamp - previous_frame, 1e-3)
            fps = 0.9 * fps + 0.1 * measured_fps
            previous_frame = timestamp
            self.latest = Frame(rgb, coordinates, timestamp, last_hand_loss, fps)