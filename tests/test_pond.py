import math
import unittest

import pygame

from koi.app import KoiApp, normalized_hand_to_screen
from koi.fish import Koi
from koi.hand_tracker import HandPosition
from koi.pond import PondSimulation
from koi.water import WaterRenderer


def _body_clearance(first: Koi, second: Koi) -> float:
    dx = first.x - second.x
    dy = first.y - second.y
    distance = max(0.001, math.hypot(dx, dy))
    ux, uy = dx / distance, dy / distance
    first_forward = abs(math.cos(first.heading) * ux + math.sin(first.heading) * uy)
    second_forward = abs(math.cos(second.heading) * ux + math.sin(second.heading) * uy)
    first_radius = math.hypot(first.length * 0.60 * first_forward, first.length * 0.20 * math.sqrt(1 - first_forward ** 2))
    second_radius = math.hypot(second.length * 0.60 * second_forward, second.length * 0.20 * math.sqrt(1 - second_forward ** 2))
    return distance - first_radius - second_radius


class KoiPondTests(unittest.TestCase):
    def test_spine_and_tail_change_during_a_turn(self):
        koi = Koi(360, 250, 150, 0.3, 4)
        koi.turn = 0.8
        koi.phase = 0.1
        first_pose = koi.body_outline()
        koi.phase = 2.4
        second_pose = koi.body_outline()
        self.assertNotEqual(first_pose, second_pose)
        self.assertGreater(koi.width_at(0.48), koi.width_at(0.08))

    def test_fish_move_independently_and_remain_spaced(self):
        pond = PondSimulation((1024, 700), fish_count=8, seed=37)
        initial = [(fish.x, fish.y, fish.heading) for fish in pond.fish]
        for _ in range(900):
            pond.update(1 / 60)
        self.assertEqual(len(pond.fish), 8)
        self.assertTrue(any((fish.x, fish.y, fish.heading) != initial[index] for index, fish in enumerate(pond.fish)))
        self.assertTrue(all(_body_clearance(a, b) >= -1.0 for index, a in enumerate(pond.fish) for b in pond.fish[index + 1 :]))

    def test_school_size_ranges_from_six_to_twenty_with_distinct_fish(self):
        pond = PondSimulation((1024, 700), fish_count=12, seed=37)
        self.assertEqual(len(pond.fish), 12)
        self.assertEqual(len({fish.pattern for fish in pond.fish}), 12)
        self.assertGreater(len({round(fish.length, 2) for fish in pond.fish}), 8)
        self.assertGreater(len({round(fish.base_speed, 2) for fish in pond.fish}), 8)
        self.assertEqual(pond.set_fish_count(6), 6)
        self.assertEqual(pond.set_fish_count(20), 20)
        self.assertEqual(pond.set_fish_count(100), 20)
        self.assertEqual(pond.set_fish_count(0), 6)

    def test_acceleration_speed_and_turn_are_bounded_at_variable_delta_times(self):
        pond = PondSimulation((1024, 700), fish_count=12, seed=37)
        pond.set_attractor((512.0, 350.0))
        for dt in (1 / 120, 1 / 30, 1 / 60) * 20:
            before = [(fish.velocity_x, fish.velocity_y, fish.heading) for fish in pond.fish]
            pond.update(dt)
            for fish, (vx, vy, heading) in zip(pond.fish, before):
                acceleration = math.hypot(fish.velocity_x - vx, fish.velocity_y - vy) / dt
                turn = abs((fish.heading - heading + math.pi) % math.tau - math.pi)
                self.assertLessEqual(acceleration, fish.base_speed * 1.45 + 1e-5)
                self.assertLessEqual(fish.speed, fish.base_speed * 1.35 + 1e-5)
                self.assertLessEqual(turn, 1.37 * dt + 1e-6)

    def test_attraction_ramps_quickly_and_releases_gradually(self):
        pond = PondSimulation((1024, 700), fish_count=12, seed=37)
        control = PondSimulation((1024, 700), fish_count=12, seed=37)
        pond.set_attractor((512.0, 350.0))
        for _ in range(12):
            pond.update(1 / 60)
            control.update(1 / 60)
        self.assertGreater(pond.strength, 0.40)
        velocity_change = sum(
            math.hypot(a.velocity_x - b.velocity_x, a.velocity_y - b.velocity_y)
            for a, b in zip(pond.fish, control.fish)
        ) / len(pond.fish)
        self.assertGreater(velocity_change, 1.0)

        engaged_strength = pond.strength
        pond.set_attractor(None)
        for _ in range(10):
            pond.update(1 / 60)
        self.assertLess(pond.strength, engaged_strength)
        self.assertGreater(pond.strength, 0.20)
        for _ in range(120):
            pond.set_attractor(None)
            pond.update(1 / 60)
        self.assertLess(pond.strength, 0.06)
        self.assertTrue(all(math.isfinite(fish.x) and math.isfinite(fish.y) for fish in pond.fish))

    def test_motion_is_consistent_across_frame_rates(self):
        simulations = []
        for fps in (30, 60, 120):
            pond = PondSimulation((1024, 700), fish_count=12, seed=37)
            for _ in range(fps):
                pond.update(1 / fps)
            simulations.append(pond)
        for other in simulations[1:]:
            mean_difference = sum(
                math.dist((a.x, a.y), (b.x, b.y))
                for a, b in zip(simulations[0].fish, other.fish)
            ) / len(other.fish)
            self.assertLess(mean_difference, 1.0)

    def test_attractor_gathers_school_without_body_overlap(self):
        pond = PondSimulation((1024, 700), fish_count=8, seed=37)
        center = (512.0, 350.0)
        before = sum(math.dist((fish.x, fish.y), center) for fish in pond.fish) / len(pond.fish)
        pond.set_attractor(center)
        for _ in range(600):
            pond.update(1 / 60)
        after = sum(math.dist((fish.x, fish.y), center) for fish in pond.fish) / len(pond.fish)
        self.assertGreater(pond.strength, 0.95)
        self.assertLess(after, before)
        self.assertTrue(all(_body_clearance(a, b) >= -1.0 for index, a in enumerate(pond.fish) for b in pond.fish[index + 1 :]))
        slots_before_release = list(pond.slot_angles)
        pond.set_attractor(None)
        for _ in range(60):
            pond.update(1 / 60)
        self.assertLess(pond.strength, 0.95)
        self.assertEqual(pond.slot_angles, slots_before_release)

    def test_fish_remain_spaced_and_inside_when_attraction_is_at_a_corner(self):
        pond = PondSimulation((1024, 700), fish_count=20, seed=37)
        pond.set_attractor((0.0, 0.0))
        for _ in range(600):
            pond.update(1 / 60)
        self.assertTrue(all(_body_clearance(a, b) >= -2.0 for i, a in enumerate(pond.fish) for b in pond.fish[i + 1 :]))
        for fish in pond.fish:
            self.assertGreaterEqual(fish.x, fish.length * 0.72 - 1e-6)
            self.assertGreaterEqual(fish.y, fish.length * 0.72 - 1e-6)
            self.assertLessEqual(fish.x, pond.size[0] - fish.length * 0.72 + 1e-6)
            self.assertLessEqual(fish.y, pond.size[1] - fish.length * 0.72 + 1e-6)

    def test_hand_sample_mapping_and_short_loss_grace(self):
        class FakeScreen:
            @staticmethod
            def get_size():
                return (1200, 800)

        class FakeHandInput:
            error = None

            def __init__(self):
                self.sample = (HandPosition(0.25, 0.75), 10.0)

            def snapshot(self):
                return self.sample

        app = KoiApp.__new__(KoiApp)
        app.screen = FakeScreen()
        app.mouse_down = False
        app.mouse_active = False
        app.smoothed_hand = None
        app.hand_seen_at = 0.0
        app.hand_present = False
        app.camera_error = None
        app.hand_input = FakeHandInput()

        point = app._interaction_point(1 / 60, 10.0)
        self.assertEqual(point, (300.0, 600.0))
        app.hand_input.sample = (None, 10.05)
        bridged = app._interaction_point(1 / 60, 10.06)
        self.assertEqual(bridged, point)
        self.assertFalse(app.hand_present)
        self.assertIsNone(app._interaction_point(1 / 60, 10.30))

    def test_mirrored_normalized_hand_maps_to_pond_window(self):
        self.assertEqual(normalized_hand_to_screen(HandPosition(0.25, 0.75), (1200, 800)), (300, 600))

    def test_water_palette_and_ripples_render(self):
        surface = pygame.Surface((640, 480))
        water = WaterRenderer(surface.get_size())
        water.add_ripple(320, 240)
        water.update(0.1, [], None, 0.0)
        water.draw(surface)
        dark_pixel = surface.get_at((320, 240))[:3]
        water.toggle_palette()
        water.draw(surface)
        sky_pixel = surface.get_at((320, 240))[:3]
        self.assertNotEqual(dark_pixel, sky_pixel)
        self.assertGreater(sky_pixel[1], dark_pixel[1])


if __name__ == "__main__":
    unittest.main()
