"""Quiet pond surface, palette switching and restrained expanding ripples."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

import pygame


@dataclass
class Ripple:
    x: float
    y: float
    age: float = 0.0
    duration: float = 1.9
    strength: float = 1.0


class WaterRenderer:
    DARK = {
        "top": (5, 16, 27),
        "bottom": (7, 28, 34),
        "light": (43, 91, 92),
        "wave": (104, 163, 161),
        "ripple": (157, 208, 197),
    }
    SKY = {
        "top": (52, 118, 133),
        "bottom": (83, 158, 158),
        "light": (169, 211, 191),
        "wave": (202, 234, 216),
        "ripple": (220, 249, 227),
    }

    def __init__(self, size: tuple[int, int], seed: int = 91) -> None:
        self.size = size
        self.palette_index = 0
        self.random = random.Random(seed)
        self.background = pygame.Surface(size)
        self.ripples: list[Ripple] = []
        self.ripple_layer = pygame.Surface(size, pygame.SRCALPHA)
        self.fish_timers: list[float] = []
        self.attractor_timer = 0.0
        self.build_background()

    @property
    def palette(self) -> dict[str, tuple[int, int, int]]:
        return self.DARK if self.palette_index == 0 else self.SKY

    @property
    def shadow_color(self) -> tuple[int, int, int]:
        return (3, 13, 19) if self.palette_index == 0 else (48, 111, 122)

    def toggle_palette(self) -> None:
        self.palette_index = 1 - self.palette_index
        self.build_background()

    def resize(self, size: tuple[int, int]) -> None:
        if size == self.size:
            return
        self.size = size
        self.background = pygame.Surface(size)
        self.ripple_layer = pygame.Surface(size, pygame.SRCALPHA)
        self.build_background()

    def build_background(self) -> None:
        width, height = self.size
        palette = self.palette
        for y in range(height):
            vertical = y / max(1, height - 1)
            smooth = vertical * vertical * (3.0 - 2.0 * vertical)
            color = tuple(round(a + (b - a) * smooth) for a, b in zip(palette["top"], palette["bottom"]))
            pygame.draw.line(self.background, color, (0, y), (width, y))

        # A soft central sheen gives depth without creating a hard oval edge.
        overlay = pygame.Surface(self.size, pygame.SRCALPHA)
        for index in range(15):
            amount = index / 14
            rx = 0.80 - amount * 0.39
            ry = 0.86 - amount * 0.40
            alpha = round((2 + amount * 12) if self.palette_index == 0 else (1 + amount * 7))
            rect = (width * (1 - rx) / 2, height * (1 - ry) / 2, width * rx, height * ry)
            pygame.draw.ellipse(overlay, (*palette["light"], alpha), rect)

        # Long, low contrast reflections. Their slight bends suggest a still pond.
        rng = random.Random(317 + width * 3 + height)
        for index in range(16):
            y0 = rng.uniform(-0.08, 1.08) * height
            x0 = rng.uniform(-0.30, 0.25) * width
            span = rng.uniform(0.38, 0.92) * width
            amp = rng.uniform(2.0, 9.0) * min(width, height) / 768
            phase = rng.uniform(0, math.tau)
            period = rng.uniform(0.35, 0.78) * width
            points = []
            for step in range(28):
                x = x0 + span * step / 27
                y = y0 + math.sin(x / period * math.tau + phase) * amp
                points.append((round(x), round(y)))
            alpha = rng.randint(7, 15) if self.palette_index == 0 else rng.randint(9, 18)
            pygame.draw.aalines(overlay, (*palette["wave"], alpha), False, points)

        # A few broken oval reflections keep the surface from looking flat.
        for index in range(7):
            cx = rng.uniform(0.05, 0.95) * width
            cy = rng.uniform(0.08, 0.93) * height
            rx = rng.uniform(24, 95) * width / 1024
            ry = rng.uniform(5, 15) * height / 768
            rect = pygame.Rect(round(cx - rx), round(cy - ry), round(rx * 2), max(2, round(ry * 2)))
            pygame.draw.ellipse(overlay, (*palette["wave"], 8 if self.palette_index == 0 else 12), rect, 1)
        self.background.blit(overlay, (0, 0))

    def update(self, dt: float, fish, attractor: tuple[float, float] | None, attraction: float) -> None:
        dt = max(0.0, min(dt, 0.05))
        self.ripples = [ripple for ripple in self.ripples if ripple.age < ripple.duration]
        for ripple in self.ripples:
            ripple.age += dt

        if len(self.fish_timers) != len(fish):
            self.fish_timers = [self.random.uniform(0.35, 2.4) for _ in fish]
        for index, koi in enumerate(fish):
            self.fish_timers[index] -= dt
            if self.fish_timers[index] <= 0:
                self.add_ripple(koi.x, koi.y, strength=0.5, duration=2.0)
                self.fish_timers[index] = self.random.uniform(2.1, 4.2)

        self.attractor_timer -= dt
        if attractor is not None and attraction > 0.1 and self.attractor_timer <= 0:
            self.add_ripple(attractor[0], attractor[1], strength=0.72, duration=2.25)
            self.attractor_timer = 0.78

    def add_ripple(self, x: float, y: float, strength: float = 1.0, duration: float = 1.9) -> None:
        self.ripples.append(Ripple(x, y, 0.0, duration, strength))

    def draw(self, surface: pygame.Surface) -> None:
        if surface.get_size() != self.size:
            self.resize(surface.get_size())
        surface.blit(self.background, (0, 0))
        self.ripple_layer.fill((0, 0, 0, 0))
        color = self.palette["ripple"]
        width, height = self.size
        line_width = max(1, round(min(width, height) / 1000))
        for ripple in self.ripples:
            progress = ripple.age / ripple.duration
            fade = max(0.0, 1.0 - progress) ** 1.7 * ripple.strength
            for ring_index in (0, 1):
                ring_progress = max(0.0, progress - ring_index * 0.11)
                radius = 8 + ring_progress * min(width, height) * 0.095
                alpha = round(22 * fade * (1.0 if ring_index == 0 else 0.72))
                if alpha <= 0:
                    continue
                pygame.draw.ellipse(
                    self.ripple_layer,
                    (*color, alpha),
                    pygame.Rect(round(ripple.x - radius), round(ripple.y - radius * 0.66), round(radius * 2), round(radius * 1.32)),
                    line_width,
                )
        surface.blit(self.ripple_layer, (0, 0))

