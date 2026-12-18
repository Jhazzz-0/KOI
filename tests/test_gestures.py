import math
import random
import unittest
from types import SimpleNamespace

from koi.gestures import CircularGestureDetector, index_finger_is_extended


class CircularGestureDetectorTests(unittest.TestCase):
    ASPECT_RATIO = 4.0 / 3.0

    def _draw_circle(
        self,
        detector: CircularGestureDetector,
        *,
        started_at: float = 0.0,
        duration: float = 1.2,
        start_angle: float = 0.0,
        end_angle: float = math.tau,
        imperfect: bool = False,
        samples: int = 48,
        aspect_ratio: float | None = None,
    ):
        aspect_ratio = aspect_ratio or self.ASPECT_RATIO
        result = None
        for index in range(samples + 1):
            progress = index / samples
            angle = start_angle + (end_angle - start_angle) * progress
            radius = 0.105
            if imperfect:
                radius *= 1.0 + 0.12 * math.sin(angle * 3.0) + 0.045 * math.cos(angle * 5.0)
            point = (
                0.5 + radius * math.cos(angle),
                0.5 + radius * aspect_ratio * math.sin(angle),
            )
            event = detector.update(
                point,
                started_at + duration * progress,
                aspect_ratio=aspect_ratio,
            )
            if event is not None:
                result = event
        return result

    def test_complete_and_imperfect_circles_are_recognized_once(self):
        for imperfect in (False, True):
            detector = CircularGestureDetector()
            gesture = self._draw_circle(detector, imperfect=imperfect)
            self.assertIsNotNone(gesture)
            self.assertAlmostEqual(gesture.center[0], 0.5, delta=0.02)
            self.assertAlmostEqual(gesture.center[1], 0.5, delta=0.025)
            self.assertGreater(gesture.width, 0.16)
            self.assertGreater(gesture.height, 0.20)
            self.assertGreater(gesture.radius, 0.08)
            self.assertAlmostEqual(gesture.completed_at - gesture.started_at, 1.2, delta=0.08)

    def test_straight_line_and_incomplete_arc_are_rejected(self):
        line_detector = CircularGestureDetector()
        for index in range(49):
            progress = index / 48
            self.assertIsNone(line_detector.update((0.2 + progress * 0.6, 0.5), progress * 1.2))

        arc_detector = CircularGestureDetector()
        self.assertIsNone(
            self._draw_circle(
                arc_detector,
                end_angle=math.pi * 1.45,
                duration=1.2,
            )
        )

    def test_small_hand_tremor_is_rejected(self):
        detector = CircularGestureDetector()
        for index in range(49):
            angle = math.tau * index / 48
            point = (0.5 + 0.012 * math.cos(angle), 0.5 + 0.012 * math.sin(angle))
            self.assertIsNone(detector.update(point, index / 40.0))

    def test_index_must_be_extended_to_record_a_stroke(self):
        landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
        landmarks[0] = SimpleNamespace(x=0.5, y=0.8)
        landmarks[5] = SimpleNamespace(x=0.5, y=0.5)
        landmarks[6] = SimpleNamespace(x=0.5, y=0.4)
        landmarks[8] = SimpleNamespace(x=0.5, y=0.2)
        self.assertTrue(index_finger_is_extended(landmarks))

        landmarks[8] = SimpleNamespace(x=0.59, y=0.43)
        self.assertFalse(index_finger_is_extended(landmarks))

        detector = CircularGestureDetector()
        for index in range(49):
            angle = math.tau * index / 48
            point = (0.5 + 0.105 * math.cos(angle), 0.5 + 0.105 * math.sin(angle))
            self.assertIsNone(detector.update(point, index / 40.0, active=False))
        self.assertEqual(detector.trajectory, ())

    def test_random_walk_does_not_complete_a_circle(self):
        detector = CircularGestureDetector()
        rng = random.Random(73)
        x, y = 0.5, 0.5
        for index in range(300):
            x = max(0.08, min(0.92, x + rng.uniform(-0.024, 0.024)))
            y = max(0.08, min(0.92, y + rng.uniform(-0.024, 0.024)))
            self.assertIsNone(detector.update((x, y), index / 30.0))

    def test_debug_segments_break_at_tracking_loss_and_fade_after_stopping(self):
        detector = CircularGestureDetector()
        for index in range(8):
            detector.update((0.2 + index * 0.018, 0.4), index / 30.0)
        detector.update(None, 0.25)
        for index in range(8):
            detector.update((0.72 + index * 0.018, 0.4), 0.3 + index / 30.0)

        segments = detector.debug_segments(0.54)
        self.assertEqual(len(segments), 2)
        self.assertGreater(detector.debug_alpha(0.54), 0)
        self.assertEqual(detector.debug_segments(1.0), ())

    def test_normalized_circle_works_with_different_camera_aspect_ratios(self):
        for aspect_ratio in (4.0 / 3.0, 16.0 / 9.0):
            with self.subTest(aspect_ratio=aspect_ratio):
                gesture = self._draw_circle(CircularGestureDetector(), aspect_ratio=aspect_ratio)
                self.assertIsNotNone(gesture)
                self.assertAlmostEqual(gesture.center[0], 0.5, delta=0.02)
                self.assertAlmostEqual(gesture.center[1], 0.5, delta=0.025)

    def test_short_tracking_loss_bridges_a_circle(self):
        detector = CircularGestureDetector()
        event = None
        samples = 48
        for index in range(samples + 1):
            if 21 <= index <= 24:
                if index == 21:
                    self.assertIsNone(detector.update(None, 1.2 * 21 / samples + 0.02))
                continue
            progress = index / samples
            angle = math.tau * progress
            point = (
                0.5 + 0.105 * math.cos(angle),
                0.5 + 0.105 * self.ASPECT_RATIO * math.sin(angle),
            )
            detected = detector.update(point, 1.2 * progress, aspect_ratio=self.ASPECT_RATIO)
            if detected is not None:
                event = detected
        self.assertIsNotNone(event)

    def test_long_tracking_loss_discards_a_partial_stroke(self):
        detector = CircularGestureDetector()
        self._draw_circle(detector, end_angle=math.pi, duration=0.7)
        self.assertGreater(len(detector.trajectory), 0)
        self.assertIsNone(detector.update(None, 1.1))
        self.assertEqual(detector.debug_segments(1.1), ())
        self.assertIsNone(
            self._draw_circle(
                detector,
                started_at=1.2,
                start_angle=math.pi,
                end_angle=math.tau,
                duration=0.7,
            )
        )

    def test_cooldown_requires_a_new_circle_to_start_after_it_expires(self):
        detector = CircularGestureDetector()
        self.assertIsNotNone(self._draw_circle(detector))
        self.assertIsNone(self._draw_circle(detector, started_at=1.3))
        self.assertIsNotNone(self._draw_circle(detector, started_at=3.0))


if __name__ == "__main__":
    unittest.main()
