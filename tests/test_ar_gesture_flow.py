import math
import unittest

import pygame

from koi.app import KoiApp, _camera_cover_point_to_screen
from koi.gestures import CircularGestureDetector
from koi.hand_tracker import HandPosition


class SimulatedHandInput:
    """Feed timestamped MediaPipe-shaped index samples through the app path."""

    def __init__(self, aspect_ratio: float) -> None:
        self.aspect_ratio = aspect_ratio
        self.reading = None
        self.sampled_at = None
        self.error = None

    def set_point(self, point: tuple[float, float] | None, timestamp: float) -> None:
        self.sampled_at = timestamp
        if point is None:
            self.reading = None
        else:
            self.reading = HandPosition(
                0.5,
                0.5,
                point[0],
                point[1],
                self.aspect_ratio,
                True,
            )

    def snapshot(self):
        return self.reading, self.sampled_at


class ARGestureFlowTests(unittest.TestCase):
    ASPECT_RATIO = 16.0 / 9.0

    def _app(self) -> KoiApp:
        app = KoiApp.__new__(KoiApp)
        app.screen = pygame.Surface((960, 600))
        app.mode = "ar"
        app.particle_koi = []
        app.next_particle_seed = 101
        app.hand_input = SimulatedHandInput(self.ASPECT_RATIO)
        app.camera_aspect_ratio = self.ASPECT_RATIO
        app.gesture_detector = CircularGestureDetector()
        app.gesture_birth_effects = []
        app.gesture_cooldown_until = 0.0
        app.confirmed_circle = None
        app.circle_confirmed_until = 0.0
        app.camera_error = None
        return app

    def _draw_circle(
        self,
        app: KoiApp,
        *,
        started_at: float,
        end_angle: float = math.tau,
        center: tuple[float, float] = (0.4, 0.55),
    ):
        event = None
        for index in range(61):
            progress = index / 60
            angle = end_angle * progress
            point = (
                center[0] + 0.105 * math.cos(angle),
                center[1] + 0.105 * self.ASPECT_RATIO * math.sin(angle),
            )
            timestamp = started_at + 1.2 * progress
            app.hand_input.set_point(point, timestamp)
            detected = app._update_circle_gesture(timestamp)
            if detected is not None:
                event = detected
                app._handle_detected_circle(detected, detected.completed_at)
        return event

    def test_valid_detector_event_creates_forming_koi_at_mirrored_camera_center(self):
        app = self._app()
        self.assertEqual(app.particle_koi, [])
        gesture = self._draw_circle(app, started_at=0.0)

        self.assertIsNotNone(gesture)
        self.assertEqual(len(app.particle_koi), 1)
        self.assertEqual(len(app.particle_koi[0].particles), 820)
        self.assertFalse(app.particle_koi[0].formed)
        expected = _camera_cover_point_to_screen(
            gesture.center,
            app.screen.get_size(),
            self.ASPECT_RATIO,
        )
        self.assertAlmostEqual(app.particle_koi[0].body.x, expected[0], places=4)
        self.assertAlmostEqual(app.particle_koi[0].body.y, expected[1], places=4)
        self.assertAlmostEqual(app.particle_koi[0].birth_origin[0], expected[0], places=4)
        self.assertAlmostEqual(app.particle_koi[0].birth_radius, gesture.radius * 1067, delta=1.0)
        self.assertEqual(len(app.gesture_birth_effects), 1)

    def test_f_uses_the_same_particle_koi_creator_without_a_gesture(self):
        app = self._app()
        self.assertTrue(app._spawn_particle_koi())
        self.assertEqual(len(app.particle_koi), 1)
        self.assertEqual(len(app.particle_koi[0].particles), 820)
        self.assertGreater(app.particle_koi[0].birth_radius, 0.0)
        self.assertEqual(app.gesture_birth_effects, [])

    def test_forming_koi_finishes_birth_and_keeps_swimming(self):
        app = self._app()
        self._draw_circle(app, started_at=0.0)
        koi = app.particle_koi[0]

        for _ in range(50):
            app._update_particle_koi(0.05)
        self.assertTrue(koi.formed)
        formed_position = (koi.body.x, koi.body.y)
        for _ in range(20):
            app._update_particle_koi(0.05)
        self.assertGreater(math.dist(formed_position, (koi.body.x, koi.body.y)), 1.0)

    def test_second_circle_adds_one_koi_and_duplicate_event_is_cooled_down(self):
        app = self._app()
        first = self._draw_circle(app, started_at=0.0)
        self.assertIsNotNone(first)
        self.assertFalse(app._handle_detected_circle(first, first.completed_at + 0.01))
        self.assertEqual(len(app.particle_koi), 1)

        second = self._draw_circle(app, started_at=3.0, center=(0.68, 0.46))
        self.assertIsNotNone(second)
        self.assertEqual(len(app.particle_koi), 2)
        self.assertEqual(len(app.gesture_birth_effects), 2)

        for index in range(2, 6):
            gesture = self._draw_circle(
                app,
                started_at=index * 3.0,
                center=(0.34 + index * 0.055, 0.5),
            )
            self.assertIsNotNone(gesture)
        self.assertEqual(len(app.particle_koi), 6)
        self.assertEqual(len(app.gesture_birth_effects), 6)

    def test_short_tracking_loss_keeps_one_birth_without_joining_the_trail(self):
        app = self._app()
        detected = None
        for index in range(61):
            progress = index / 60
            timestamp = 1.2 * progress
            if index == 25:
                app.hand_input.set_point(None, timestamp)
                app._update_circle_gesture(timestamp)
                continue
            angle = math.tau * progress
            point = (
                0.4 + 0.105 * math.cos(angle),
                0.55 + 0.105 * self.ASPECT_RATIO * math.sin(angle),
            )
            app.hand_input.set_point(point, timestamp)
            event = app._update_circle_gesture(timestamp)
            if event is not None:
                detected = event
                app._handle_detected_circle(event, timestamp)

        self.assertIsNotNone(detected)
        self.assertGreaterEqual(len(detected.trajectory_segments), 2)
        self.assertEqual(len(app.particle_koi), 1)

    def test_incomplete_circle_and_straight_line_do_not_create_koi(self):
        app = self._app()
        self.assertIsNone(self._draw_circle(app, started_at=0.0, end_angle=math.pi * 1.45))
        self.assertEqual(app.particle_koi, [])

        for index in range(61):
            progress = index / 60
            timestamp = 2.0 + progress * 1.2
            app.hand_input.set_point((0.15 + progress * 0.7, 0.5), timestamp)
            self.assertIsNone(app._update_circle_gesture(timestamp))
        self.assertEqual(app.particle_koi, [])

    def test_circle_events_are_ignored_in_pond_mode(self):
        app = self._app()
        gesture = self._draw_circle(app, started_at=0.0)
        app.mode = "pond"
        app.particle_koi.clear()
        self.assertFalse(app._handle_detected_circle(gesture, 3.0))
        self.assertEqual(app.particle_koi, [])


if __name__ == "__main__":
    unittest.main()
