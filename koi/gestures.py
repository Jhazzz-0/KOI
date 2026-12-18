"""Index-finger activation and time-based circle detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence


def index_finger_is_extended(landmarks: Sequence[object], aspect_ratio: float = 4.0 / 3.0) -> bool:
    """Return whether MediaPipe landmarks show a mostly straight index finger."""
    if len(landmarks) <= 8:
        return False

    aspect_ratio = max(1.0e-6, float(aspect_ratio))

    def point(index: int) -> tuple[float, float]:
        landmark = landmarks[index]
        return float(landmark.x), float(landmark.y) / aspect_ratio

    wrist, mcp, pip, tip = (point(index) for index in (0, 5, 6, 8))

    def distance(first: tuple[float, float], second: tuple[float, float]) -> float:
        return math.dist(first, second)

    mcp_to_pip = distance(mcp, pip)
    wrist_to_pip = distance(wrist, pip)
    if mcp_to_pip < 1.0e-5 or wrist_to_pip < 1.0e-5:
        return False

    # A straight finger extends beyond its PIP joint and points away from the MCP.
    mcp_to_tip_ratio = distance(mcp, tip) / mcp_to_pip
    wrist_to_tip_ratio = distance(wrist, tip) / wrist_to_pip
    proximal = (mcp[0] - pip[0], mcp[1] - pip[1])
    distal = (tip[0] - pip[0], tip[1] - pip[1])
    denominator = max(1.0e-6, math.hypot(*proximal) * math.hypot(*distal))
    straightness = (proximal[0] * distal[0] + proximal[1] * distal[1]) / denominator
    return mcp_to_tip_ratio >= 1.6 and wrist_to_tip_ratio >= 1.08 and straightness <= -0.30


@dataclass(frozen=True)
class CircleGesture:
    """A recognized loop in normalized camera coordinates."""

    center: tuple[float, float]
    width: float
    height: float
    radius: float
    started_at: float
    completed_at: float
    aspect_ratio: float = 1.0
    trajectory_segments: tuple[tuple[tuple[float, float], ...], ...] = ()


@dataclass(frozen=True)
class _GestureSample:
    x: float
    y: float
    timestamp: float
    break_before: bool = False


class CircularGestureDetector:
    """Recognize a closed circular stroke while the index finger is extended."""

    HISTORY_SECONDS = 2.7
    DEBUG_HISTORY_SECONDS = 1.8
    TRAIL_FADE_SECONDS = 0.34
    MIN_DURATION = 0.42
    MAX_DURATION = 2.5
    MAX_TRACKING_GAP = 0.22
    MIN_SAMPLES = 14
    MIN_EXTENT = 0.085
    MIN_PATH_LENGTH = 0.27
    MIN_TURN = 4.8
    MAX_TURN = 7.8
    COOLDOWN = 0.9
    SMOOTHING_SECONDS = 0.035
    MIN_MOVEMENT = 0.0018

    def __init__(self) -> None:
        self._history: deque[_GestureSample] = deque()
        self._debug_history: deque[_GestureSample] = deque()
        self._smoothed: tuple[float, float] | None = None
        self._last_sample_at: float | None = None
        self._last_motion_point: tuple[float, float] | None = None
        self._last_motion_at: float | None = None
        self._break_before_next = True
        self._cooldown_until = 0.0

    @property
    def trajectory(self) -> tuple[tuple[float, float], ...]:
        """Recent debug points; rendering should use ``debug_segments`` instead."""
        return tuple((sample.x, sample.y) for sample in self._debug_history)

    def debug_segments(self, now: float) -> tuple[tuple[tuple[float, float], ...], ...]:
        """Return separate trail runs, never joining points across a tracking gap."""
        if not self._debug_history or now - self._debug_history[-1].timestamp > self.TRAIL_FADE_SECONDS:
            return ()

        segments: list[list[tuple[float, float]]] = []
        for sample in self._debug_history:
            if sample.break_before or not segments:
                segments.append([])
            segments[-1].append((sample.x, sample.y))
        return tuple(tuple(segment) for segment in segments if segment)

    def debug_alpha(self, now: float) -> int:
        """Fade the debug line after the finger stops or tracking is lost."""
        if not self._debug_history:
            return 0
        age = max(0.0, now - self._debug_history[-1].timestamp)
        return round(210 * max(0.0, 1.0 - age / self.TRAIL_FADE_SECONDS))

    def clear(self) -> None:
        """Forget the current stroke and its debug trail."""
        self._reset_stroke()
        self._debug_history.clear()

    def _reset_stroke(self) -> None:
        self._history.clear()
        self._smoothed = None
        self._last_sample_at = None
        self._last_motion_point = None
        self._last_motion_at = None
        self._break_before_next = True

    def update(
        self,
        point: tuple[float, float] | None,
        timestamp: float,
        *,
        aspect_ratio: float = 1.0,
        active: bool = True,
    ) -> CircleGesture | None:
        """Add an active normalized index point and return a circle at most once.

        ``active`` means MediaPipe sees the index extended. A short tracking gap
        preserves circle evidence, but starts a separate visible trail segment.
        Coordinates are lightly smoothed; long gaps and inactive fingers reset it.
        """
        timestamp = float(timestamp)
        if not active:
            self._reset_stroke()
            return None

        if point is None:
            self._break_before_next = True
            self._smoothed = None
            self._last_sample_at = None
            if self._history and timestamp - self._history[-1].timestamp > self.MAX_TRACKING_GAP:
                self._reset_stroke()
            return None

        if self._history:
            elapsed = timestamp - self._history[-1].timestamp
            if elapsed <= 0.0:
                return None
            if elapsed > self.MAX_TRACKING_GAP:
                self._reset_stroke()

        if timestamp < self._cooldown_until:
            self._reset_stroke()
            self._debug_history.clear()
            return None

        x = max(0.0, min(1.0, float(point[0])))
        y = max(0.0, min(1.0, float(point[1])))
        if self._smoothed is None or self._last_sample_at is None:
            self._smoothed = (x, y)
        else:
            dt = max(0.0, timestamp - self._last_sample_at)
            blend = 1.0 - math.exp(-dt / self.SMOOTHING_SECONDS)
            self._smoothed = (
                self._smoothed[0] + (x - self._smoothed[0]) * blend,
                self._smoothed[1] + (y - self._smoothed[1]) * blend,
            )
        self._last_sample_at = timestamp

        metric_y = self._smoothed[1] / max(1.0e-6, float(aspect_ratio))
        metric_point = (self._smoothed[0], metric_y)
        if self._last_motion_point is not None:
            movement = math.dist(metric_point, self._last_motion_point)
            if movement < self.MIN_MOVEMENT:
                if self._last_motion_at is not None and timestamp - self._last_motion_at > self.TRAIL_FADE_SECONDS:
                    self._reset_stroke()
                return None

        sample = _GestureSample(
            self._smoothed[0],
            self._smoothed[1],
            timestamp,
            break_before=self._break_before_next,
        )
        self._history.append(sample)
        self._debug_history.append(sample)
        self._break_before_next = False
        self._last_motion_point = metric_point
        self._last_motion_at = timestamp
        while self._history and timestamp - self._history[0].timestamp > self.HISTORY_SECONDS:
            self._history.popleft()
        while self._debug_history and timestamp - self._debug_history[0].timestamp > self.DEBUG_HISTORY_SECONDS:
            self._debug_history.popleft()

        gesture = self._find_circle(max(1.0e-6, float(aspect_ratio)))
        if gesture is not None:
            self._reset_stroke()
            self._debug_history.clear()
            self._cooldown_until = timestamp + self.COOLDOWN
        return gesture

    def _find_circle(self, aspect_ratio: float) -> CircleGesture | None:
        samples = tuple(self._history)
        if len(samples) < self.MIN_SAMPLES:
            return None

        end = samples[-1]
        for start_index, start in enumerate(samples[:-1]):
            duration = end.timestamp - start.timestamp
            if duration < self.MIN_DURATION:
                continue
            if duration > self.MAX_DURATION:
                break
            if len(samples) - start_index < self.MIN_SAMPLES:
                continue
            gesture = self._measure_circle(samples[start_index:], aspect_ratio)
            if gesture is not None:
                stroke_samples = samples[start_index:]
                segments: list[list[tuple[float, float]]] = []
                for sample in stroke_samples:
                    if sample.break_before or not segments:
                        segments.append([])
                    segments[-1].append((sample.x, sample.y))
                return CircleGesture(
                    center=gesture.center,
                    width=gesture.width,
                    height=gesture.height,
                    radius=gesture.radius,
                    started_at=start.timestamp,
                    completed_at=end.timestamp,
                    aspect_ratio=aspect_ratio,
                    trajectory_segments=tuple(
                        tuple(segment) for segment in segments if segment
                    ),
                )
        return None

    def _measure_circle(
        self,
        samples: tuple[_GestureSample, ...],
        aspect_ratio: float,
    ) -> CircleGesture | None:
        xs = [sample.x for sample in samples]
        ys = [sample.y for sample in samples]
        low_x, high_x = min(xs), max(xs)
        low_y, high_y = min(ys), max(ys)
        width = high_x - low_x
        height = high_y - low_y
        metric_width = width
        metric_height = height / aspect_ratio
        radius = (metric_width + metric_height) * 0.25
        if min(metric_width, metric_height) < self.MIN_EXTENT:
            return None
        if radius < self.MIN_EXTENT * 0.5:
            return None

        shape_ratio = metric_width / max(metric_height, 1.0e-6)
        if not 0.45 <= shape_ratio <= 2.2:
            return None

        center_x = (low_x + high_x) * 0.5
        center_y = (low_y + high_y) * 0.5
        metric_center_y = center_y / aspect_ratio
        offsets = [
            (sample.x - center_x, sample.y / aspect_ratio - metric_center_y)
            for sample in samples
        ]
        radii = [math.hypot(dx, dy) for dx, dy in offsets]
        mean_radius = sum(radii) / len(radii)
        if mean_radius < self.MIN_EXTENT * 0.5:
            return None
        radial_spread = math.sqrt(sum((value - mean_radius) ** 2 for value in radii) / len(radii)) / mean_radius
        if radial_spread > 0.48 or min(radii) < mean_radius * 0.30 or max(radii) > mean_radius * 1.8:
            return None

        path_length = sum(
            math.hypot(offsets[index][0] - offsets[index - 1][0], offsets[index][1] - offsets[index - 1][1])
            for index in range(1, len(offsets))
        )
        if path_length < max(self.MIN_PATH_LENGTH, mean_radius * 3.6):
            return None

        start_x, start_y = offsets[0]
        end_x, end_y = offsets[-1]
        if math.hypot(end_x - start_x, end_y - start_y) > max(0.025, mean_radius * 0.38):
            return None

        angles = [math.atan2(dy, dx) for dx, dy in offsets]
        signed_turn = 0.0
        absolute_turn = 0.0
        covered_directions: set[int] = set()
        for angle in angles:
            bucket = int(((angle + math.pi) / math.tau) * 12) % 12
            covered_directions.add(bucket)
        for index in range(1, len(angles)):
            delta = (angles[index] - angles[index - 1] + math.pi) % math.tau - math.pi
            signed_turn += delta
            absolute_turn += abs(delta)

        turn = abs(signed_turn)
        if not self.MIN_TURN <= turn <= self.MAX_TURN:
            return None
        if absolute_turn < 1.0e-6 or turn / absolute_turn < 0.72 or len(covered_directions) < 8:
            return None

        return CircleGesture(
            center=(center_x, center_y),
            width=width,
            height=height,
            radius=mean_radius,
            started_at=samples[0].timestamp,
            completed_at=samples[-1].timestamp,
        )
