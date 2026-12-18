import os
from types import SimpleNamespace
import unittest

os.environ["SDL_VIDEODRIVER"] = "dummy"

import pygame

from koi.app import KoiApp, _draw_ar_ripples, _style_camera_surface


class KoiAppModeTests(unittest.TestCase):
    def setUp(self):
        self.app = KoiApp(SimpleNamespace(fullscreen=False, no_camera=True, camera=0))
        pygame.event.clear()

    def tearDown(self):
        if self.app.hand_input is not None:
            self.app.hand_input.close()
        pygame.event.clear()
        pygame.display.quit()

    def _press(self, key: int, character: str) -> None:
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, unicode=character))
        self.assertTrue(self.app._handle_events())

    def test_application_starts_in_empty_ar_with_a_no_camera_notice(self):
        self.assertEqual(self.app.mode, "ar")
        self.assertEqual(self.app.particle_koi, [])
        self.assertIn("SIN CÁMARA", self.app._status_text())

    def test_a_toggles_both_modes_and_f_is_ar_only(self):
        self._press(pygame.K_f, "f")
        self.assertEqual(len(self.app.particle_koi), 1)

        self._press(pygame.K_a, "a")
        self.assertEqual(self.app.mode, "pond")
        pond_count = len(self.app.pond.fish)
        particle_count = len(self.app.particle_koi)
        self._press(pygame.K_f, "f")
        self.assertEqual(len(self.app.pond.fish), pond_count)
        self.assertEqual(len(self.app.particle_koi), particle_count)

        self._press(pygame.K_a, "a")
        self.assertEqual(self.app.mode, "ar")

    def test_ar_allows_ten_particle_koi_and_respects_the_limit(self):
        for _ in range(10):
            self._press(pygame.K_f, "f")
        self.assertEqual(len(self.app.particle_koi), 10)
        self._press(pygame.K_f, "f")
        self.assertEqual(len(self.app.particle_koi), 10)

    def test_camera_tone_is_dark_monochrome_with_a_cool_cast(self):
        source = pygame.Surface((1, 1))
        source.fill((255, 0, 0))
        styled = _style_camera_surface(source)
        red, green, blue, _ = styled.get_at((0, 0))
        self.assertLess(red, green)
        self.assertLess(green, blue)
        self.assertLess(blue, 150)

    def test_hand_movement_adds_limited_ripples_that_fade(self):
        self.app._update_ar_ripples((120.0, 140.0), 0.0)
        self.assertEqual(self.app.ar_ripples, [])
        self.app._update_ar_ripples((145.0, 140.0), 0.2)
        self.assertEqual(len(self.app.ar_ripples), 1)

        glow = pygame.Surface(self.app.screen.get_size(), pygame.SRCALPHA)
        _draw_ar_ripples(glow, self.app.ar_ripples, 0.25)
        self.assertGreater(glow.get_bounding_rect(min_alpha=1).width, 0)

        self.app._update_ar_ripples((145.0, 140.0), 0.4)
        self.assertEqual(len(self.app.ar_ripples), 1)
        self.app._update_ar_ripples(None, 2.0)
        self.assertEqual(self.app.ar_ripples, [])


if __name__ == "__main__":
    unittest.main()
