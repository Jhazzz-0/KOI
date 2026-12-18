"""Single-window Pygame installation with a private camera input."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
from typing import Any

import pygame

from .gestures import CircleGesture, CircularGestureDetector
from .hand_tracker import HandInput, HandPosition
from .particle_koi import ParticleKoi, make_static_ar_background
from .pond import PondSimulation
from .water import WaterRenderer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
MAX_AR_KOI = 10
AR_GESTURE_COOLDOWN = 0.9
CAMERA_TONE_MULTIPLIER = (132, 153, 184)
CAMERA_COOL_LIFT = (2, 6, 14)
AR_RIPPLE_LIFETIME = 1.35
AR_RIPPLE_INTERVAL = 0.13
AR_RIPPLE_MOVE_RATIO = 0.012
AR_RIPPLE_RADIUS_RATIO = 0.16
MAX_AR_RIPPLES = 10


def normalized_hand_to_screen(position: HandPosition, size: tuple[int, int]) -> tuple[float, float]:
    """Scale already-mirrored MediaPipe palm coordinates to the pond window."""
    return (position.x * size[0], position.y * size[1])


def _camera_view_rect(size: tuple[int, int], aspect_ratio: float) -> pygame.Rect:
    """Letterbox the normalized camera coordinate space without stretching it."""
    width, height = size
    aspect_ratio = max(1.0e-6, aspect_ratio)
    if width / max(1, height) >= aspect_ratio:
        view_height = height
        view_width = round(view_height * aspect_ratio)
    else:
        view_width = width
        view_height = round(view_width / aspect_ratio)
    return pygame.Rect((width - view_width) // 2, (height - view_height) // 2, view_width, view_height)


def _camera_point_to_screen(
    point: tuple[float, float],
    size: tuple[int, int],
    aspect_ratio: float,
) -> tuple[int, int]:
    view = _camera_view_rect(size, aspect_ratio)
    return (round(view.left + point[0] * view.width), round(view.top + point[1] * view.height))


def _camera_cover_rect(size: tuple[int, int], aspect_ratio: float) -> pygame.Rect:
    """Scale camera video to cover the window while preserving its aspect ratio."""
    width, height = size
    aspect_ratio = max(1.0e-6, aspect_ratio)
    if width / max(1, height) >= aspect_ratio:
        scaled_width = width
        scaled_height = round(width / aspect_ratio)
    else:
        scaled_height = height
        scaled_width = round(height * aspect_ratio)
    return pygame.Rect((width - scaled_width) // 2, (height - scaled_height) // 2, scaled_width, scaled_height)


def _camera_cover_point_to_screen(
    point: tuple[float, float],
    size: tuple[int, int],
    aspect_ratio: float,
) -> tuple[float, float]:
    view = _camera_cover_rect(size, aspect_ratio)
    return (view.left + point[0] * view.width, view.top + point[1] * view.height)


def _style_camera_surface(source: pygame.Surface) -> pygame.Surface:
    """Desaturate, darken and cool-tint a camera frame for the AR pond."""
    styled = pygame.transform.grayscale(source)
    styled.fill(CAMERA_TONE_MULTIPLIER, special_flags=pygame.BLEND_RGB_MULT)
    styled.fill(CAMERA_COOL_LIFT, special_flags=pygame.BLEND_RGB_ADD)
    return styled


def _draw_ar_ripples(
    glow_surface: pygame.Surface,
    ripples: list[tuple[float, float, float]],
    now: float,
) -> None:
    """Render soft concentric rings left by recent hand movement."""
    width, height = glow_surface.get_size()
    max_radius = min(width, height) * AR_RIPPLE_RADIUS_RATIO
    for x, y, born_at in ripples:
        age = max(0.0, now - born_at)
        if age >= AR_RIPPLE_LIFETIME:
            continue
        for ring_index in range(3):
            ring_age = age - ring_index * 0.16
            if ring_age < 0.0:
                continue
            progress = ring_age / AR_RIPPLE_LIFETIME
            radius = round(4.0 + max_radius * progress)
            alpha = round(92 * (1.0 - progress) ** 1.45)
            color = (139, 220, 238) if ring_index != 1 else (122, 186, 230)
            pygame.draw.circle(
                glow_surface,
                (*color, alpha // 4),
                (round(x), round(y)),
                radius,
                width=3,
            )
            pygame.draw.circle(
                glow_surface,
                (*color, alpha),
                (round(x), round(y)),
                radius,
                width=1,
            )


def _draw_ar_gesture_feedback(
    surface: pygame.Surface,
    glow_surface: pygame.Surface,
    detector: CircularGestureDetector,
    effects: list[tuple[CircleGesture, float]],
    now: float,
    aspect_ratio: float,
) -> None:
    """Draw the live finger ribbon and the short circle-to-koi energy spiral."""
    size = surface.get_size()
    active_alpha = detector.debug_alpha(now)
    if active_alpha:
        for segment in detector.debug_segments(now):
            if len(segment) < 2:
                continue
            points = [_camera_cover_point_to_screen(point, size, aspect_ratio) for point in segment]
            pygame.draw.aalines(glow_surface, (255, 183, 98, active_alpha // 3), False, points)
            pygame.draw.aalines(glow_surface, (255, 245, 220, active_alpha), False, points)
            # A few moving pinpricks make the live line feel luminous while
            # keeping the finger path thin and readable.
            stride = max(5, len(points) // 7)
            for index in range(stride // 2, len(points), stride):
                px, py = points[index]
                twinkle = 0.65 + 0.35 * math.sin(now * 9.0 + index)
                pygame.draw.circle(
                    glow_surface,
                    (255, 224, 160, round(active_alpha * twinkle)),
                    (round(px), round(py)),
                    1,
                )

    retained: list[tuple[CircleGesture, float]] = []
    for gesture, started_at in effects:
        age = max(0.0, now - started_at)
        if age > 1.0:
            continue
        retained.append((gesture, started_at))
        segments = [
            [_camera_cover_point_to_screen(point, size, gesture.aspect_ratio) for point in segment]
            for segment in gesture.trajectory_segments
        ]
        points = [point for segment in segments for point in segment]
        if len(points) < 12:
            rect = _camera_cover_rect(size, gesture.aspect_ratio)
            center = _camera_cover_point_to_screen(gesture.center, size, gesture.aspect_ratio)
            radius_x = gesture.width * rect.width * 0.5
            radius_y = gesture.height * rect.height * 0.5
            points = [
                (center[0] + math.cos(index * math.tau / 48) * radius_x,
                 center[1] + math.sin(index * math.tau / 48) * radius_y)
                for index in range(48)
            ]

        center = _camera_cover_point_to_screen(gesture.center, size, gesture.aspect_ratio)
        if age <= 0.24:
            fade = max(0.0, 1.0 - age / 0.24)
            color = (255, 218, 145, round(235 * fade))
            for segment in segments:
                if len(segment) >= 2:
                    pygame.draw.aalines(glow_surface, color, False, segment)
                    pygame.draw.lines(glow_surface, (255, 182, 83, round(38 * fade)), False, segment, 3)

        if 0.12 <= age <= 0.94:
            progress = min(1.0, max(0.0, (age - 0.12) / 0.82))
            remaining = 1.0 - progress
            stride = max(1, len(points) // 40)
            for index in range(0, len(points), stride):
                px, py = points[index]
                dx, dy = px - center[0], py - center[1]
                angle = math.atan2(dy, dx) + progress * math.tau * 1.65
                radius = math.hypot(dx, dy) * remaining ** 1.12
                x = center[0] + math.cos(angle) * radius
                y = center[1] + math.sin(angle) * radius
                alpha = round(220 * remaining)
                color = (255, 221, 155, alpha) if index % 3 else (255, 249, 229, alpha)
                pygame.draw.circle(glow_surface, color, (round(x), round(y)), 1 if index % 2 else 2)
                if index % 3 == 0:
                    pygame.draw.circle(glow_surface, (*color[:3], round(42 * remaining)), (round(x), round(y)), 4)

    effects[:] = retained


def _draw_panel(
    surface: pygame.Surface,
    fonts: tuple[pygame.font.Font, pygame.font.Font],
    status: str,
    mode: str = "pond",
) -> None:
    width, height = surface.get_size()
    panel_width = min(332, width - 32)
    panel_height = 96
    panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
    pygame.draw.rect(panel, (4, 15, 22, 194), panel.get_rect(), border_radius=13)
    pygame.draw.rect(panel, (173, 211, 205, 33), panel.get_rect(), width=1, border_radius=13)
    title_font, small_font = fonts
    panel.blit(title_font.render("KOI", True, (232, 242, 231)), (17, 11))
    subtitle = "MODO AR · TRAZA CÍRCULO" if mode == "ar" else "MODO POND"
    controls = "F prueba · A POND · H HUD" if mode == "ar" else "H HUD · A AR · G trazo · B agua · +/- peces"
    panel.blit(small_font.render(subtitle, True, (125, 184, 177)), (62, 16))
    panel.blit(small_font.render(status, True, (220, 229, 216)), (17, 42))
    panel.blit(small_font.render(controls, True, (142, 166, 162)), (17, 69))
    surface.blit(panel, (16, 16))


def _draw_gesture_debug(
    surface: pygame.Surface,
    detector: CircularGestureDetector,
    font: pygame.font.Font,
    gesture: CircleGesture | None,
    confirmed_until: float,
    now: float,
    aspect_ratio: float,
    *,
    show_trajectory: bool,
) -> None:
    """Draw a thin, smoothed debug path and a short circle confirmation."""
    size = surface.get_size()
    if show_trajectory:
        segments = detector.debug_segments(now)
        alpha = detector.debug_alpha(now)
        if alpha and segments:
            overlay = pygame.Surface(size, pygame.SRCALPHA)
            color = (104, 223, 231, alpha)
            for segment in segments:
                if len(segment) >= 2:
                    points = [_camera_point_to_screen(point, size, aspect_ratio) for point in segment]
                    pygame.draw.aalines(overlay, color, False, points)
            surface.blit(overlay, (0, 0))

    if gesture is None or now >= confirmed_until:
        return

    center = _camera_point_to_screen(gesture.center, size, aspect_ratio)
    view = _camera_view_rect(size, aspect_ratio)
    box_width = max(36, round(gesture.width * view.width))
    box_height = max(36, round(gesture.height * view.height))
    ellipse = pygame.Rect(0, 0, box_width, box_height)
    ellipse.center = center
    pygame.draw.ellipse(surface, (113, 235, 221), ellipse, width=2)
    pygame.draw.circle(surface, (238, 246, 223), center, 3)

    label = font.render("CÍRCULO DETECTADO", True, (210, 248, 236))
    label_rect = label.get_rect(midbottom=(center[0], ellipse.top - 8))
    label_rect.clamp_ip(surface.get_rect())
    surface.blit(label, label_rect)


class KoiApp:
    def __init__(self, args: argparse.Namespace) -> None:
        pygame.display.init()
        pygame.font.init()
        info = pygame.display.Info()
        self.window_size = (min(1180, max(800, info.current_w - 64)), min(790, max(540, info.current_h - 92)))
        self.fullscreen = bool(args.fullscreen)
        self.screen = self._create_display()
        pygame.display.set_caption("KOI — Interactive Pond")
        pygame.mouse.set_visible(False)

        self.clock = pygame.time.Clock()
        self.pond = PondSimulation(self.screen.get_size(), fish_count=12)
        self.water = WaterRenderer(self.screen.get_size())
        self.mode = "ar"
        self.particle_koi: list[ParticleKoi] = []
        self.next_particle_seed = 101
        self.panel_visible = True
        self.mouse_down = False
        self.mouse_active = False
        self.smoothed_hand: tuple[float, float] | None = None
        self.hand_seen_at = 0.0
        self.hand_present = False
        self.gesture_detector = CircularGestureDetector()
        self.gesture_trace_visible = False
        self.gesture_birth_effects: list[tuple[CircleGesture, float]] = []
        self.gesture_cooldown_until = 0.0
        self.index_follow_point: tuple[float, float] | None = None
        self.hand_ripple_point: tuple[float, float] | None = None
        self.ar_ripples: list[tuple[float, float, float]] = []
        self._last_ripple_point: tuple[float, float] | None = None
        self._last_ripple_at = 0.0
        self.camera_aspect_ratio = 4.0 / 3.0
        self.confirmed_circle: CircleGesture | None = None
        self.circle_confirmed_until = 0.0
        self.camera_error: str | None = None
        self.hand_input: HandInput | None = None
        self._camera_source_surface: pygame.Surface | None = None
        self._camera_render_surface: pygame.Surface | None = None
        self._camera_render_rect: pygame.Rect | None = None
        self._camera_frame_at: float | None = None
        self._camera_render_size: tuple[int, int] | None = None
        self.ar_camera_available = False
        self._resize_ar_surfaces()
        if args.no_camera:
            self.camera_error = "Cámara desactivada mediante --no-camera"
        else:
            try:
                self.hand_input = HandInput(MODEL_PATH, camera_index=args.camera)
            except (RuntimeError, OSError) as exc:
                self.camera_error = str(exc)
                print(f"KOI continuará sin cámara: {exc}", file=sys.stderr)

    def _resize_ar_surfaces(self) -> None:
        size = self.screen.get_size()
        self.static_ar_background = make_static_ar_background(size)
        self.particle_glow = pygame.Surface(size, pygame.SRCALPHA)
        self.particle_trails = pygame.Surface(size, pygame.SRCALPHA)
        self.ar_ripples.clear()
        self._last_ripple_point = None
        self._camera_source_surface = None
        self._camera_render_surface = None
        self._camera_render_rect = None
        self._camera_frame_at = None
        self._camera_render_size = None

    def _create_display(self) -> pygame.Surface:
        if self.fullscreen:
            return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        return pygame.display.set_mode(self.window_size, pygame.RESIZABLE)

    def _set_fullscreen(self, enabled: bool) -> None:
        if enabled == self.fullscreen:
            return
        if self.fullscreen:
            current = self.screen.get_size()
            if current[0] > 0 and current[1] > 0:
                self.window_size = current
            self.fullscreen = False
            self.screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
        else:
            self.window_size = self.screen.get_size()
            self.fullscreen = True
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        pygame.mouse.set_visible(False)
        size = self.screen.get_size()
        self.pond.resize(size)
        self.water.resize(size)
        self._resize_ar_surfaces()

    def _toggle_mode(self) -> None:
        self.mode = "ar" if self.mode == "pond" else "pond"
        self.gesture_detector.clear()
        self.gesture_birth_effects.clear()
        self.index_follow_point = None
        self.hand_ripple_point = None
        self.ar_ripples.clear()
        self._last_ripple_point = None
        self.confirmed_circle = None
        self.circle_confirmed_until = 0.0

    def _spawn_particle_koi(self, gesture: CircleGesture | None = None) -> bool:
        if len(self.particle_koi) >= MAX_AR_KOI:
            return False

        width, height = self.screen.get_size()
        point = (width * 0.5, height * 0.5)
        birth_radius: float
        fish_length: float
        now = time.monotonic()
        if gesture is not None:
            aspect_ratio = max(1.0e-6, gesture.aspect_ratio)
            self.camera_aspect_ratio = aspect_ratio
            view = _camera_cover_rect((width, height), aspect_ratio)
            point = _camera_cover_point_to_screen(gesture.center, (width, height), aspect_ratio)
            birth_radius = max(2.0, gesture.radius * view.width)
            minimum_length = min(width, height) * 0.20
            maximum_length = min(width, height) * 0.43
            fish_length = max(minimum_length, min(maximum_length, birth_radius * 1.62))
        else:
            fish_length = min(width, height) * (0.25 + (self.next_particle_seed % 5) * 0.018)
            birth_radius = fish_length * 0.55
        if gesture is None and self.hand_input is not None:
            reading, sampled_at = self.hand_input.snapshot()
            if reading is not None and sampled_at is not None and now - sampled_at <= 0.25:
                self.camera_aspect_ratio = reading.aspect_ratio
                point = _camera_cover_point_to_screen(
                    (reading.x, reading.y),
                    (width, height),
                    reading.aspect_ratio,
                )

        seed = self.next_particle_seed
        self.next_particle_seed += 1
        count = len(self.particle_koi)
        if gesture is None and count:
            angle = count * 2.399963229728653
            ring = fish_length * (0.58 + 0.25 * math.sqrt(count))
            point = (point[0] + math.cos(angle) * ring, point[1] + math.sin(angle) * ring)
        if gesture is None:
            margin = fish_length * 0.62
            point = (
                max(margin, min(width - margin, point[0])),
                max(margin, min(height - margin, point[1])),
            )
        heading = (seed * 2.399963229728653) % math.tau
        self.particle_koi.append(
            ParticleKoi(
                point[0],
                point[1],
                fish_length,
                heading,
                seed,
                speed=fish_length * (0.19 + (seed % 4) * 0.018),
                birth_origin=point,
                birth_radius=birth_radius,
            )
        )
        return True

    def _handle_detected_circle(self, gesture: CircleGesture, now: float) -> bool:
        """Send a single AR detector event through the same koi creator as F."""
        if self.mode != "ar" or now < self.gesture_cooldown_until:
            return False
        if not self._spawn_particle_koi(gesture):
            return False
        self.gesture_cooldown_until = now + AR_GESTURE_COOLDOWN
        self.confirmed_circle = gesture
        self.circle_confirmed_until = now + 0.35
        self.gesture_birth_effects.append((gesture, now))
        return True

    def _draw_ar_background(self, now: float) -> bool:
        if self.hand_input is not None:
            frame, sampled_at = self.hand_input.camera_snapshot()
            if frame is not None and sampled_at is not None and now - sampled_at <= 0.8:
                frame_height, frame_width = frame.shape[:2]
                aspect_ratio = frame_width / max(1.0, float(frame_height))
                size = self.screen.get_size()
                cache_is_current = (
                    sampled_at == self._camera_frame_at
                    and size == self._camera_render_size
                    and self._camera_render_surface is not None
                    and self._camera_render_rect is not None
                )
                if not cache_is_current:
                    source_size = (frame_width, frame_height)
                    raw_camera_surface = pygame.image.frombuffer(
                        frame.tobytes(), source_size, "RGB"
                    ).copy()
                    self._camera_source_surface = _style_camera_surface(raw_camera_surface)
                    rect = _camera_cover_rect(size, aspect_ratio)
                    self._camera_render_surface = pygame.transform.smoothscale(
                        self._camera_source_surface,
                        rect.size,
                    )
                    self._camera_render_rect = rect
                    self._camera_frame_at = sampled_at
                    self._camera_render_size = size
                self.screen.blit(self._camera_render_surface, self._camera_render_rect)
                self.camera_aspect_ratio = aspect_ratio
                self.ar_camera_available = True
                return True

        self.screen.blit(self.static_ar_background, (0, 0))
        self.ar_camera_available = False
        return False

    def _update_ar_ripples(self, point: tuple[float, float] | None, now: float) -> None:
        self.ar_ripples[:] = [
            ripple for ripple in self.ar_ripples
            if now - ripple[2] < AR_RIPPLE_LIFETIME
        ]
        if point is None:
            self._last_ripple_point = None
            return
        if self._last_ripple_point is None:
            self._last_ripple_point = point
            self._last_ripple_at = now
            return

        movement = math.dist(point, self._last_ripple_point)
        min_movement = min(self.screen.get_size()) * AR_RIPPLE_MOVE_RATIO
        if movement < min_movement or now - self._last_ripple_at < AR_RIPPLE_INTERVAL:
            return
        self.ar_ripples.append((point[0], point[1], now))
        if len(self.ar_ripples) > MAX_AR_RIPPLES:
            del self.ar_ripples[:-MAX_AR_RIPPLES]
        self._last_ripple_point = point
        self._last_ripple_at = now

    def _update_particle_koi(
        self,
        dt: float,
        follow_point: tuple[float, float] | None = None,
        now: float = 0.0,
    ) -> None:
        forces = [[0.0, 0.0] for _ in self.particle_koi]
        for first_index, first in enumerate(self.particle_koi):
            for second_index in range(first_index + 1, len(self.particle_koi)):
                second = self.particle_koi[second_index]
                dx = first.body.x - second.body.x
                dy = first.body.y - second.body.y
                distance = math.hypot(dx, dy)
                if distance < 1.0e-5:
                    angle = (first.seed * 1.9 + second.seed * 2.7) % math.tau
                    dx, dy = math.cos(angle) * 0.01, math.sin(angle) * 0.01
                    distance = 0.01
                threshold = (first.body.length + second.body.length) * 0.58
                if distance < threshold:
                    strength = min(1.0, (threshold - distance) / max(1.0, threshold * 0.55))
                    ux, uy = dx / distance, dy / distance
                    forces[first_index][0] += ux * strength
                    forces[first_index][1] += uy * strength
                    forces[second_index][0] -= ux * strength
                    forces[second_index][1] -= uy * strength

        for force in forces:
            magnitude = math.hypot(*force)
            if magnitude > 2.5:
                force[0] *= 2.5 / magnitude
                force[1] *= 2.5 / magnitude
        size = self.screen.get_size()
        for koi, force in zip(self.particle_koi, forces):
            goal = None
            goal_strength = 0.0
            if follow_point is not None and koi.formed:
                orbit = koi.seed * 2.399963229728653 + now * 0.48
                radius = koi.body.length * (0.55 + 0.10 * math.sin(now * 0.63 + koi.seed))
                goal = (
                    follow_point[0] + math.cos(orbit) * radius,
                    follow_point[1] + math.sin(orbit) * radius * 0.72,
                )
                goal_strength = 0.27
            koi.update(
                dt,
                size,
                tuple(force),
                goal=goal,
                goal_strength=goal_strength,
                orbit_center=follow_point,
            )

    def _handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.VIDEORESIZE and not self.fullscreen:
                width, height = max(800, event.w), max(540, event.h)
                self.window_size = (width, height)
                self.screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
                self.pond.resize(self.screen.get_size())
                self.water.resize(self.screen.get_size())
                self._resize_ar_surfaces()
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return False
                if event.key == pygame.K_h:
                    self.panel_visible = not self.panel_visible
                elif event.key == pygame.K_b and self.mode == "pond":
                    self.water.toggle_palette()
                elif event.key == pygame.K_g and self.mode == "pond":
                    self.gesture_trace_visible = not self.gesture_trace_visible
                elif event.key == pygame.K_a:
                    self._toggle_mode()
                elif event.key == pygame.K_f and self.mode == "ar":
                    self._spawn_particle_koi()
                elif event.key == pygame.K_F11:
                    self._set_fullscreen(not self.fullscreen)
                elif self.mode == "pond" and event.unicode in ("+", "="):
                    self.pond.set_fish_count(len(self.pond.fish) + 1)
                elif self.mode == "pond" and event.unicode == "-":
                    self.pond.set_fish_count(len(self.pond.fish) - 1)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self.mouse_down = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self.mouse_down = False
        return True

    def _interaction_point(self, dt: float, now: float) -> tuple[float, float] | None:
        size = self.screen.get_size()
        self.mouse_active = self.mouse_down
        if self.mouse_active:
            candidate = tuple(map(float, pygame.mouse.get_pos()))
            self.hand_present = False
        else:
            candidate = None
            if self.hand_input is not None:
                reading, sampled_at = self.hand_input.snapshot()
                self.camera_error = self.hand_input.error or self.camera_error
                is_fresh = reading is not None and sampled_at is not None and now - sampled_at <= 0.18
                if is_fresh:
                    candidate = normalized_hand_to_screen(reading, size)
                    self.hand_seen_at = max(self.hand_seen_at, sampled_at)
                    self.hand_present = True
                else:
                    self.hand_present = False
                    # Bridge short detector gaps without pretending a stale frame
                    # is new or extending the loss grace period indefinitely.
                    if now - self.hand_seen_at < 0.24:
                        candidate = self.smoothed_hand

        if candidate is None:
            return None
        if self.smoothed_hand is None or self.mouse_active:
            self.smoothed_hand = candidate
        else:
            blend = 1.0 - math.exp(-dt * 10.0)
            self.smoothed_hand = (
                self.smoothed_hand[0] + (candidate[0] - self.smoothed_hand[0]) * blend,
                self.smoothed_hand[1] + (candidate[1] - self.smoothed_hand[1]) * blend,
            )
        return self.smoothed_hand

    def _status_text(self) -> str:
        if self.mode == "ar":
            if self.ar_camera_available:
                return f"CÁMARA EN VIVO · {len(self.particle_koi)} KOI"
            if self.camera_error:
                return f"SIN CÁMARA · F PRUEBA · {len(self.particle_koi)} KOI"
            return f"CARGANDO CÁMARA · {len(self.particle_koi)} KOI"
        if self.mouse_active:
            return "PUNTO ACTIVO · RATÓN"
        if self.hand_present:
            return "PALMA DETECTADA · ATRACCIÓN SUAVE"
        if self.camera_error:
            return "CÁMARA NO DISPONIBLE · CLICK PARA PROBAR"
        if self.hand_input is None:
            return "MODO RATÓN · CLICK Y ARRASTRA"
        return "ESPERANDO MANO · CLICK PARA PROBAR"

    def _update_circle_gesture(self, now: float) -> CircleGesture | None:
        point: tuple[float, float] | None = None
        sample_at = now
        active = False
        self.index_follow_point = None
        self.hand_ripple_point = None
        if self.hand_input is not None:
            self.camera_error = self.hand_input.error or self.camera_error
            reading, sampled_at = self.hand_input.snapshot()
            is_fresh = reading is not None and sampled_at is not None and now - sampled_at <= 0.18
            if is_fresh and reading is not None:
                self.camera_aspect_ratio = reading.aspect_ratio
                sample_at = sampled_at
                self.hand_ripple_point = _camera_cover_point_to_screen(
                    (reading.x, reading.y),
                    self.screen.get_size(),
                    reading.aspect_ratio,
                )
                if reading.index_extended and reading.index_x is not None and reading.index_y is not None:
                    point = (reading.index_x, reading.index_y)
                    active = True
                    self.index_follow_point = _camera_cover_point_to_screen(
                        point,
                        self.screen.get_size(),
                        reading.aspect_ratio,
                    )
                    self.hand_ripple_point = self.index_follow_point
            else:
                # Preserve evidence across a brief detector loss; the detector
                # expires it after MAX_TRACKING_GAP and fades the debug path.
                active = True

        gesture = self.gesture_detector.update(
            point,
            sample_at,
            aspect_ratio=self.camera_aspect_ratio,
            active=active,
        )
        if gesture is not None:
            self.confirmed_circle = gesture
            self.circle_confirmed_until = now + 1.25
        return gesture

    def run(self) -> int:
        title_font = pygame.font.SysFont("dejavusans", max(15, round(min(self.screen.get_size()) * 0.022)), bold=True)
        small_font = pygame.font.SysFont("dejavusans", max(11, round(min(self.screen.get_size()) * 0.015)))
        try:
            running = True
            while running:
                dt = min(self.clock.tick(60) / 1000.0, 0.05)
                running = self._handle_events()
                now = time.monotonic()
                if self.mode == "pond":
                    point = self._interaction_point(dt, now)
                    self._update_circle_gesture(now)
                    self.pond.set_attractor(point)
                    self.pond.update(dt)
                    self.water.update(dt, self.pond.fish, self.pond.attractor if self.pond.strength > 0.05 else None, self.pond.strength)
                    self.water.draw(self.screen)
                    self.pond.draw(self.screen, self.water.shadow_color)
                    _draw_gesture_debug(
                        self.screen,
                        self.gesture_detector,
                        small_font,
                        None,
                        0.0,
                        now,
                        self.camera_aspect_ratio,
                        show_trajectory=self.gesture_trace_visible,
                    )
                else:
                    self._draw_ar_background(now)
                    gesture = self._update_circle_gesture(now)
                    if gesture is not None:
                        self._handle_detected_circle(gesture, now)
                    self._update_ar_ripples(self.hand_ripple_point, now)
                    self._update_particle_koi(dt, self.index_follow_point, now)
                    self.particle_trails.fill((0, 0, 0, 0))
                    self.particle_glow.fill((0, 0, 0, 0))
                    _draw_ar_ripples(self.particle_glow, self.ar_ripples, now)
                    for koi in sorted(self.particle_koi, key=lambda item: item.body.y):
                        koi.draw(self.screen, self.particle_glow, self.particle_trails, now)
                    _draw_ar_gesture_feedback(
                        self.screen,
                        self.particle_glow,
                        self.gesture_detector,
                        self.gesture_birth_effects,
                        now,
                        self.camera_aspect_ratio,
                    )
                    self.screen.blit(self.particle_trails, (0, 0))
                    self.screen.blit(self.particle_glow, (0, 0))
                if self.panel_visible:
                    _draw_panel(self.screen, (title_font, small_font), self._status_text(), self.mode)
                pygame.display.flip()
        finally:
            if self.hand_input is not None:
                self.hand_input.close()
            pygame.mouse.set_visible(True)
            pygame.display.quit()
        return 0


def render_preview(output_dir: Path, size: tuple[int, int] = (1024, 700)) -> list[Path]:
    """Create stills and a short motion capture without opening a camera/window."""
    from PIL import Image

    pygame.font.init()
    output_dir.mkdir(parents=True, exist_ok=True)
    fish = PondSimulation(size, fish_count=12, seed=37)
    water = WaterRenderer(size)
    surface = pygame.Surface(size)
    fonts = (
        pygame.font.SysFont("dejavusans", 17, bold=True),
        pygame.font.SysFont("dejavusans", 12),
    )
    paths: list[Path] = []

    def draw_frame(status: str) -> Image.Image:
        water.draw(surface)
        fish.draw(surface, water.shadow_color)
        _draw_panel(surface, fonts, status)
        raw = pygame.image.tostring(surface, "RGB")
        return Image.frombytes("RGB", size, raw)

    # The first still shows independent swimming in the default dark palette.
    for _ in range(150):
        fish.update(1 / 30)
        water.update(1 / 30, fish.fish, None, 0.0)
    dark_path = output_dir / "pond-dark.png"
    draw_frame("MODO RATÓN · CLICK Y ARRASTRA").save(dark_path)
    paths.append(dark_path)

    water.toggle_palette()
    for _ in range(75):
        fish.update(1 / 30)
        water.update(1 / 30, fish.fish, None, 0.0)
    sky_path = output_dir / "pond-celeste.png"
    draw_frame("AGUA CELESTE · TECLA B").save(sky_path)
    paths.append(sky_path)

    # Demonstrate following without drawing a cursor, hand or marker.
    frames: list[Image.Image] = []
    step = 1 / 30
    for index in range(180):
        elapsed = index * step
        if elapsed >= 1.25:
            progress = elapsed - 1.25
            point = (
                size[0] * (0.52 + 0.16 * math.sin(progress * 0.46)),
                size[1] * (0.53 + 0.12 * math.cos(progress * 0.38)),
            )
            fish.set_attractor(point)
        else:
            fish.set_attractor(None)
        fish.update(step)
        water.update(step, fish.fish, fish.attractor if fish.strength > 0.05 else None, fish.strength)
        if index % 2 == 0:
            frames.append(draw_frame("PUNTO INVISIBLE · MOVIMIENTO DE PRUEBA"))

    gif_path = output_dir / "pond-motion.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=67,
        loop=0,
        optimize=True,
        disposal=2,
    )
    paths.append(gif_path)
    attraction_path = output_dir / "pond-attraction.png"
    frames[-1].save(attraction_path)
    paths.append(attraction_path)
    return paths


def render_ar_preview(output_dir: Path, size: tuple[int, int] = (1024, 700)) -> list[Path]:
    """Render the AR particle birth on a static background without a camera."""
    from PIL import Image

    pygame.font.init()
    output_dir.mkdir(parents=True, exist_ok=True)
    surface = pygame.Surface(size)
    background = make_static_ar_background(size)
    glow = pygame.Surface(size, pygame.SRCALPHA)
    trails = pygame.Surface(size, pygame.SRCALPHA)
    label_font = pygame.font.SysFont("dejavusans", 14)
    center = (size[0] * 0.5, size[1] * 0.5)
    koi = ParticleKoi(
        center[0],
        center[1],
        min(size) * 0.30,
        -0.12,
        73,
        birth_origin=center,
        birth_radius=min(size) * 0.15,
    )
    paths: list[Path] = []

    def draw_frame(
        elapsed: float,
        *,
        show_koi: bool = True,
        detector: CircularGestureDetector | None = None,
        effects: list[tuple[CircleGesture, float]] | None = None,
        ripples: list[tuple[float, float, float]] | None = None,
    ) -> Image.Image:
        surface.blit(background, (0, 0))
        glow.fill((0, 0, 0, 0))
        trails.fill((0, 0, 0, 0))
        if ripples:
            _draw_ar_ripples(glow, ripples, elapsed)
        if show_koi:
            koi.draw(surface, glow, trails, elapsed)
        if detector is not None or effects:
            _draw_ar_gesture_feedback(
                surface,
                glow,
                detector or CircularGestureDetector(),
                effects if effects is not None else [],
                elapsed,
                4.0 / 3.0,
            )
        surface.blit(trails, (0, 0))
        surface.blit(glow, (0, 0))
        status = label_font.render("FONDO ESTÁTICO · CÁMARA NO DISPONIBLE EN ESTE ENTORNO", True, (220, 229, 235))
        panel = pygame.Surface((status.get_width() + 26, status.get_height() + 18), pygame.SRCALPHA)
        pygame.draw.rect(panel, (5, 13, 22, 165), panel.get_rect(), border_radius=9)
        panel.blit(status, (13, 9))
        surface.blit(panel, (18, 18))
        raw = pygame.image.tostring(surface, "RGB")
        return Image.frombytes("RGB", size, raw)

    still_path = output_dir / "ar-camera-static.png"
    draw_frame(0.0, show_koi=False).save(still_path)
    paths.append(still_path)

    ripple_path = output_dir / "ar-water-ripples.png"
    ripple_center = (size[0] * 0.42, size[1] * 0.54)
    draw_frame(
        0.40,
        show_koi=False,
        ripples=[(ripple_center[0], ripple_center[1], 0.0)],
    ).save(ripple_path)
    paths.append(ripple_path)

    # An almost closed, simulated finger loop demonstrates the live AR ribbon.
    gesture_preview = CircularGestureDetector()
    preview_duration = 1.15
    for index in range(61):
        progress = index / 60
        angle = math.tau * 0.93 * progress
        point = (
            0.5 + 0.15 * math.cos(angle),
            0.5 + 0.15 * (4.0 / 3.0) * math.sin(angle),
        )
        gesture_preview.update(
            point,
            preview_duration * progress,
            aspect_ratio=4.0 / 3.0,
        )
    circle_path = output_dir / "ar-circle-completing.png"
    draw_frame(preview_duration, show_koi=False, detector=gesture_preview).save(circle_path)
    paths.append(circle_path)

    birth_detector = CircularGestureDetector()
    birth_gesture: CircleGesture | None = None
    for index in range(61):
        progress = index / 60
        angle = math.tau * progress
        point = (
            0.5 + 0.15 * math.cos(angle),
            0.5 + 0.15 * (4.0 / 3.0) * math.sin(angle),
        )
        detected = birth_detector.update(
            point,
            preview_duration * progress,
            aspect_ratio=4.0 / 3.0,
        )
        if detected is not None:
            birth_gesture = detected
    if birth_gesture is not None:
        # Keep the synthetic birth at time zero so each saved phase shows the
        # same event evolving alongside the particle fish.
        birth_gesture = CircleGesture(
            center=birth_gesture.center,
            width=birth_gesture.width,
            height=birth_gesture.height,
            radius=birth_gesture.radius,
            started_at=0.0,
            completed_at=0.0,
            aspect_ratio=birth_gesture.aspect_ratio,
            trajectory_segments=birth_gesture.trajectory_segments,
        )

    phase_frames = (
        (0.34, "ar-circle-spiral.png"),
        (0.50, "ar-forming-25.png"),
        (1.10, "ar-forming-55.png"),
        (1.72, "ar-forming-82.png"),
        (2.20, "ar-formed.png"),
        (3.45, "ar-swimming.png"),
    )
    frames: list[Image.Image] = []
    elapsed = 0.0
    step = 1 / 30
    next_phase = 0
    total_frames = round(3.7 / step)
    for index in range(total_frames):
        koi.update(step, size)
        elapsed += step
        if next_phase < len(phase_frames) and elapsed >= phase_frames[next_phase][0]:
            phase_path = output_dir / phase_frames[next_phase][1]
            birth_effects = [(birth_gesture, 0.0)] if birth_gesture is not None else []
            image = draw_frame(elapsed, effects=birth_effects)
            image.save(phase_path)
            paths.append(phase_path)
            next_phase += 1
        if index % 2 == 0:
            birth_effects = [(birth_gesture, 0.0)] if birth_gesture is not None else []
            frames.append(draw_frame(elapsed, effects=birth_effects))

    animation_path = output_dir / "ar-particle-birth.gif"
    frames[0].save(
        animation_path,
        save_all=True,
        append_images=frames[1:],
        duration=67,
        loop=0,
        optimize=True,
        disposal=2,
    )
    paths.append(animation_path)
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KOI — Interactive Pond")
    parser.add_argument("--fullscreen", action="store_true", help="iniciar a pantalla completa")
    parser.add_argument("--camera", type=int, default=0, help="índice de la cámara (0 por defecto)")
    parser.add_argument("--no-camera", action="store_true", help="sin cámara: fondo estático en AR y ratón en POND")
    parser.add_argument("--preview", nargs="?", const=str(PROJECT_ROOT / "captures"), help="guardar PNG y GIF de la simulación y salir")
    parser.add_argument("--preview-ar", nargs="?", const=str(PROJECT_ROOT / "captures"), help="guardar capturas del nacimiento AR sin abrir cámara")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.preview_ar is not None:
        pygame.font.init()
        try:
            for path in render_ar_preview(Path(args.preview_ar)):
                print(path)
        finally:
            pygame.quit()
        return 0
    if args.preview is not None:
        pygame.font.init()
        try:
            for path in render_preview(Path(args.preview)):
                print(path)
        finally:
            pygame.quit()
        return 0
    return KoiApp(args).run()

