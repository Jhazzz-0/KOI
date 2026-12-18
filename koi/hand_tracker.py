"""Threaded OpenCV input for normalized hands and the in-window AR camera feed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any

from .gestures import index_finger_is_extended


@dataclass(frozen=True)
class HandPosition:
    """Palm center plus the index fingertip used for circle gestures."""

    x: float
    y: float
    index_x: float | None = None
    index_y: float | None = None
    aspect_ratio: float = 4.0 / 3.0
    index_extended: bool = False


class HandTracker:
    """Run MediaPipe and retain only the latest mirrored RGB frame and hand points."""

    def __init__(self, model_path: Path, camera_index: int = 0) -> None:
        try:
            import cv2
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("Faltan OpenCV o MediaPipe. Instala requirements.txt.") from exc

        if not model_path.is_file():
            raise RuntimeError(f"Falta el modelo de mano: {model_path}")
        self.cv2 = cv2
        self.mp: Any = mp
        self.latest_frame: Any | None = None
        self.camera = cv2.VideoCapture(camera_index)
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            raise RuntimeError(
                f"No se pudo abrir la cámara {camera_index}; puede estar desconectada, "
                "ocupada por otro proceso o sin permisos."
            )

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.timestamp_ms = -1
        try:
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.50,
                min_tracking_confidence=0.55,
            )
            self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        except Exception:
            self.camera.release()
            self.camera = None
            raise

    def read(self) -> HandPosition | None:
        self.latest_frame = None
        ok, frame = self.camera.read()
        if not ok or frame is None:
            return None

        # Match a mirrored camera preview and share the same orientation with landmarks.
        frame = self.cv2.flip(frame, 1)
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        # This immutable RGB array is handed to the Pygame thread as its AR background.
        self.latest_frame = rgb
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        self.timestamp_ms = max(time.monotonic_ns() // 1_000_000, self.timestamp_ms + 1)
        result = self.landmarker.detect_for_video(image, int(self.timestamp_ms))
        if not result.hand_landmarks:
            return None

        landmarks = result.hand_landmarks[0]
        # Average wrist and palm-base landmarks rather than the moving fingertips.
        indices = (0, 5, 9, 13, 17)
        x = sum(float(landmarks[index].x) for index in indices) / len(indices)
        y = sum(float(landmarks[index].y) for index in indices) / len(indices)
        height, width = frame.shape[:2]
        index_tip = landmarks[8]
        index_x = float(index_tip.x)
        index_y = float(index_tip.y)
        aspect_ratio = width / max(1.0, float(height))
        return HandPosition(
            max(0.0, min(1.0, x)),
            max(0.0, min(1.0, y)),
            max(0.0, min(1.0, index_x)),
            max(0.0, min(1.0, index_y)),
            aspect_ratio,
            index_finger_is_extended(landmarks, aspect_ratio),
        )

    def close(self) -> None:
        landmarker = getattr(self, "landmarker", None)
        camera = getattr(self, "camera", None)
        self.landmarker = None
        self.camera = None
        self.latest_frame = None
        try:
            if landmarker is not None:
                landmarker.close()
        finally:
            if camera is not None:
                camera.release()


class HandInput:
    """Poll camera off the Pygame thread; expose normalized hand positions only."""

    def __init__(self, model_path: Path, camera_index: int = 0) -> None:
        self.tracker = HandTracker(model_path, camera_index)
        self._position: HandPosition | None = None
        self._sampled_at: float | None = None
        self._camera_frame: Any | None = None
        self._camera_frame_at: float | None = None
        self._sample_lock = threading.Lock()
        self.error: str | None = None
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="koi-hand-tracker", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                sampled_at = time.monotonic()
                position = self.tracker.read()
                frame = self.tracker.latest_frame
                with self._sample_lock:
                    self._position = position
                    self._sampled_at = sampled_at
                    self._camera_frame = frame
                    self._camera_frame_at = sampled_at if frame is not None else None
                if position is None:
                    time.sleep(0.004)
        except Exception as exc:
            self.error = str(exc)
            with self._sample_lock:
                self._position = None
                self._sampled_at = time.monotonic()
                self._camera_frame = None
                self._camera_frame_at = None
        finally:
            self.tracker.close()

    def snapshot(self) -> tuple[HandPosition | None, float | None]:
        """Return the latest hand point and when its camera frame was processed."""
        with self._sample_lock:
            return self._position, self._sampled_at

    def camera_snapshot(self) -> tuple[Any | None, float | None]:
        """Return the latest mirrored RGB camera frame for the AR window."""
        with self._sample_lock:
            return self._camera_frame, self._camera_frame_at

    def close(self) -> None:
        self._stop.set()
        self.thread.join(timeout=1.0)
        # If a camera read was stalled, the daemon thread will finish it on exit.

