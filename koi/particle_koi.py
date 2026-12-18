"""Koi formed from particles mapped onto the existing deforming fish geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from functools import lru_cache

import pygame

from .fish import Koi


Vec = tuple[float, float]
RGB = tuple[int, int, int]

_WHITE: tuple[RGB, ...] = ((255, 249, 233), (230, 241, 245), (248, 246, 233))
_ORANGE: tuple[RGB, ...] = ((255, 126, 54), (246, 83, 48), (255, 158, 70))
_RED: tuple[RGB, ...] = ((224, 55, 50), (247, 77, 52))
_GOLD: tuple[RGB, ...] = ((255, 210, 103), (255, 230, 159))
_TAIL_POLYGON = (
    (0.13, -0.030), (0.08, -0.075), (0.005, -0.145), (-0.08, -0.180),
    (-0.165, -0.205), (-0.105, -0.075), (-0.075, 0.0), (-0.105, 0.075),
    (-0.165, 0.205), (-0.08, 0.180), (0.005, 0.145), (0.08, 0.075), (0.13, 0.030),
)
_PECTORAL_FIN = (
    (0.66, 0.068), (0.59, 0.125), (0.53, 0.20), (0.47, 0.185),
    (0.45, 0.15), (0.47, 0.11), (0.51, 0.10),
)
_DORSAL_FIN = ((0.61, -0.012), (0.55, -0.044), (0.48, -0.031), (0.51, 0.0))
_ANAL_FIN = ((0.28, -0.010), (0.22, -0.036), (0.16, -0.026), (0.19, 0.0))


@lru_cache(maxsize=512)
def _core_sprite(color: RGB, radius: int) -> pygame.Surface:
    diameter = radius * 2 + 1
    sprite = pygame.Surface((diameter, diameter), pygame.SRCALPHA)
    pygame.draw.circle(sprite, (*color, 255), (radius, radius), radius)
    return sprite


@lru_cache(maxsize=512)
def _glow_sprite(color: RGB, radius: int) -> pygame.Surface:
    glow_radius = radius + 3
    diameter = glow_radius * 2 + 1
    sprite = pygame.Surface((diameter, diameter), pygame.SRCALPHA)
    center = (glow_radius, glow_radius)
    pygame.draw.circle(sprite, (*color, 16), center, glow_radius)
    pygame.draw.circle(sprite, (*color, 40), center, max(1, radius + 1))
    return sprite


@dataclass
class _Particle:
    kind: str
    q: float
    lateral: float
    color: RGB
    radius: int
    start_x: float
    start_y: float
    start_angle: float
    start_radius: float
    delay: float
    travel_time: float
    phase: float
    has_trail: bool
    x: float
    y: float
    previous_x: float
    previous_y: float


def _inside_polygon(point: Vec, polygon: tuple[Vec, ...]) -> bool:
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x1, y1 = previous
        x2, y2 = current
        crosses = (y1 > y) != (y2 > y)
        if crosses and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
        previous = current
    return inside


def _sample_polygon(polygon: tuple[Vec, ...], count: int, rng: random.Random) -> list[Vec]:
    """Take a jittered, even sample from a small fin or tail polygon."""
    low_q = min(point[0] for point in polygon)
    high_q = max(point[0] for point in polygon)
    low_side = min(point[1] for point in polygon)
    high_side = max(point[1] for point in polygon)
    area = max(1.0e-6, (high_q - low_q) * (high_side - low_side))
    cell_size = math.sqrt(area / max(1.0, count * 1.5))
    columns = max(2, math.ceil((high_q - low_q) / cell_size))
    rows = max(2, math.ceil((high_side - low_side) / cell_size))
    cell_q = (high_q - low_q) / columns
    cell_side = (high_side - low_side) / rows
    candidates = [
        (low_q + (column + 0.5) * cell_q, low_side + (row + 0.5) * cell_side)
        for column in range(columns)
        for row in range(rows)
        if _inside_polygon(
            (low_q + (column + 0.5) * cell_q, low_side + (row + 0.5) * cell_side),
            polygon,
        )
    ]
    rng.shuffle(candidates)

    if len(candidates) >= count:
        points = [candidates[round(index * (len(candidates) - 1) / max(1, count - 1))] for index in range(count)]
    else:
        points = list(candidates)
        attempts = 0
        while len(points) < count and attempts < count * 100:
            candidate = (rng.uniform(low_q, high_q), rng.uniform(low_side, high_side))
            if _inside_polygon(candidate, polygon):
                points.append(candidate)
            attempts += 1

    jittered: list[Vec] = []
    for q, side in points:
        candidate = (
            q + rng.uniform(-0.20, 0.20) * cell_q,
            side + rng.uniform(-0.20, 0.20) * cell_side,
        )
        jittered.append(candidate if _inside_polygon(candidate, polygon) else (q, side))
    return jittered


def _pattern_color(koi: Koi, q: float, side: float, rng: random.Random) -> RGB:
    for mark in koi.markings:
        if _inside_polygon((q, side), mark.outline):
            if mark.color[0] < 100:
                return rng.choice(_RED)
            return rng.choice(_ORANGE if rng.random() > 0.22 else _RED)
    if rng.random() < 0.055:
        return rng.choice(_GOLD)
    if rng.random() < 0.035:
        return (194, 226, 241)
    return rng.choice(_WHITE)


class ParticleKoi:
    """A deforming koi whose body, fins and tail are made from luminous points."""

    # Keep each silhouette dense while leaving enough headroom for ten koi.
    # The geometry and pattern coordinates are unchanged; only their samples
    # are lighter than the original single-fish prototype.
    BODY_PARTICLES = 600
    TAIL_PARTICLES = 80
    PECTORAL_PARTICLES = 34
    SMALL_FIN_PARTICLES = 14
    FORMATION_DURATION = 2.1

    def __init__(
        self,
        x: float,
        y: float,
        length: float,
        heading: float,
        seed: int,
        *,
        speed: float | None = None,
        birth_origin: Vec | None = None,
        birth_radius: float | None = None,
    ) -> None:
        self.random = random.Random(seed)
        self.seed = seed
        self.body = Koi(x, y, length, heading, seed, speed=speed or length * 0.22)
        self.body.wander_timer = self.random.uniform(0.5, 1.4)
        self.age = 0.0
        self.birth_origin = birth_origin or (x, y)
        self.birth_radius = max(0.0, float(birth_radius or 0.0))
        self._birth_particle_index = 0
        self.particles = self._make_particles()

    @property
    def formed(self) -> bool:
        return self.age >= self.FORMATION_DURATION

    @property
    def formation_progress(self) -> float:
        return min(1.0, self.age / self.FORMATION_DURATION)

    def _make_particles(self) -> list[_Particle]:
        rng = self.random
        particles: list[_Particle] = []
        # Match the longitudinal spacing to the side-to-side spacing; a very
        # narrow q grid makes visible rows instead of a filled body.
        columns = max(48, min(160, round(self.body.length / 2.8)))
        q_values = [(index + 0.5) / columns for index in range(columns)]
        weights = [self.body.width_at(q) for q in q_values]
        total_weight = sum(weights)
        quotas = [self.BODY_PARTICLES * weight / total_weight for weight in weights]
        counts = [math.floor(value) for value in quotas]
        for index in sorted(range(columns), key=lambda item: quotas[item] - counts[item], reverse=True)[: self.BODY_PARTICLES - sum(counts)]:
            counts[index] += 1

        for column, count in enumerate(counts):
            if count <= 0:
                continue
            step_q = 1.0 / columns
            for row in range(count):
                q = min(0.997, max(0.003, q_values[column] + rng.uniform(-0.68, 0.68) * step_q))
                side = -1.0 + (row + 0.5) * 2.0 / count + rng.uniform(-0.68, 0.68) * 2.0 / count
                side = max(-0.98, min(0.98, side))
                particles.append(self._new_particle("body", q, side, _pattern_color(self.body, q, side, rng), 0.08))

        for q, side in _sample_polygon(_TAIL_POLYGON, self.TAIL_PARTICLES, rng):
            color = rng.choice(_GOLD) if rng.random() < 0.20 else rng.choice(_WHITE)
            if abs(side) < 0.052 and rng.random() < 0.40:
                color = rng.choice(_ORANGE)
            particles.append(self._new_particle("tail", q, side, color, 0.64))

        for sign in (-1.0, 1.0):
            pectoral = tuple((q, side * sign) for q, side in _PECTORAL_FIN)
            for q, side in _sample_polygon(pectoral, self.PECTORAL_PARTICLES, rng):
                color = rng.choice(_GOLD) if rng.random() < 0.17 else rng.choice(_WHITE)
                particles.append(self._new_particle("pectoral", q, side, color, 0.40))

            for polygon, delay in ((_DORSAL_FIN, 0.36), (_ANAL_FIN, 0.42)):
                mirrored = tuple((q, side * sign) for q, side in polygon)
                for q, side in _sample_polygon(mirrored, self.SMALL_FIN_PARTICLES, rng):
                    color = rng.choice(_GOLD) if rng.random() < 0.24 else rng.choice(_WHITE)
                    particles.append(self._new_particle("fin", q, side, color, delay))

            # Tiny bright eyes have a warm rim and a dark center; the rest of
            # the fish remains entirely particle geometry, without an outline.
            eye_q, eye_side = 0.92, sign * 0.61
            for index in range(7):
                angle = math.tau * index / 7
                q = eye_q + math.cos(angle) * 0.013
                side = eye_side + math.sin(angle) * 0.065
                particles.append(self._new_particle("body", q, side, rng.choice(_GOLD), 0.10))
            particles.append(self._new_particle("body", eye_q, eye_side, (45, 48, 57), 0.10, dark=True))

        return particles

    def _new_particle(self, kind: str, q: float, lateral: float, color: RGB, phase: float, *, dark: bool = False) -> _Particle:
        rng = self.random
        if self.birth_radius > 0.0:
            # Spread the birth particles evenly around the gesture circle. The
            # tiny jitter keeps the ring luminous without looking mechanical.
            angle = self._birth_particle_index * 2.399963229728653 + rng.uniform(-0.035, 0.035)
            radius = self.birth_radius * rng.uniform(0.94, 1.06)
            self._birth_particle_index += 1
        else:
            angle = rng.uniform(0.0, math.tau)
            radius = self.body.length * rng.uniform(0.10, 0.58)
        start_x = self.body.x + math.cos(angle) * radius
        start_y = self.body.y + math.sin(angle) * radius * 0.68
        if kind == "body":
            delay = 0.03 + 0.17 * abs(q - 0.52) + rng.uniform(0.0, 0.045)
            travel_time = rng.uniform(0.88, 1.12)
        elif kind in ("fin", "pectoral"):
            delay = phase + rng.uniform(0.0, 0.10)
            travel_time = rng.uniform(0.82, 1.02)
        else:
            delay = 0.62 + rng.uniform(0.0, 0.12)
            travel_time = rng.uniform(0.86, 1.08)
        return _Particle(
            kind=kind,
            q=q,
            lateral=lateral,
            color=color,
            radius=1 if dark or rng.random() < 0.64 else 2,
            start_x=start_x,
            start_y=start_y,
            start_angle=angle,
            start_radius=radius,
            delay=delay,
            travel_time=travel_time,
            phase=rng.uniform(0.0, math.tau),
            has_trail=(not dark and rng.random() < 0.13),
            x=start_x,
            y=start_y,
            previous_x=start_x,
            previous_y=start_y,
        )

    def _target(self, particle: _Particle) -> Vec:
        if particle.kind == "body":
            return self.body.point(particle.q, particle.lateral, animated=True)
        lateral = particle.lateral
        if particle.kind == "pectoral":
            beat = math.sin(self.body.phase * 1.7 + self.body.fin_phase) * 0.035
            influence = max(0.0, min(1.0, (particle.q - 0.45) / 0.21))
            lateral += math.copysign(beat * influence, particle.lateral)
        return self.body.point_offset(particle.q, lateral, animated=True)

    def _birth_position(self, particle: _Particle, elapsed: float) -> Vec:
        if self.birth_radius > 0.0:
            progress = min(1.0, max(0.0, elapsed / 0.72))
            eased = progress * progress * (3.0 - 2.0 * progress)
            radius = particle.start_radius * (1.0 - 0.66 * eased)
            angle = particle.start_angle + elapsed * 4.2
            return (
                self.birth_origin[0] + math.cos(angle) * radius,
                self.birth_origin[1] + math.sin(angle) * radius,
            )
        angle = particle.start_angle + elapsed * 0.75
        radius = particle.start_radius * (1.0 - 0.06 * elapsed)
        return (
            self.body.x + math.cos(angle) * radius,
            self.body.y + math.sin(angle) * radius * 0.68,
        )

    def update(
        self,
        dt: float,
        size: tuple[int, int],
        separation: Vec = (0.0, 0.0),
        *,
        goal: Vec | None = None,
        goal_strength: float = 0.0,
        orbit_center: Vec | None = None,
    ) -> None:
        dt = max(0.0, min(float(dt), 0.05))
        if dt <= 0.0:
            return
        was_formed = self.formed
        self.age += dt
        if was_formed:
            self.body.advance(dt, size, goal, goal_strength, separation, orbit_center=orbit_center)
        else:
            self.body.phase = (self.body.phase + dt * 1.25) % math.tau
            self.body.fin_phase = (self.body.fin_phase + dt * 1.7) % math.tau

        for particle in self.particles:
            particle.previous_x = particle.x
            particle.previous_y = particle.y
            target_x, target_y = self._target(particle)
            if self.age < particle.delay:
                particle.x, particle.y = self._birth_position(particle, self.age)
            elif self.age < particle.delay + particle.travel_time:
                progress = (self.age - particle.delay) / particle.travel_time
                eased = 1.0 - (1.0 - progress) ** 3
                start_x, start_y = self._birth_position(particle, particle.delay)
                particle.x = start_x + (target_x - start_x) * eased
                particle.y = start_y + (target_y - start_y) * eased
            elif self.formed:
                follow = 1.0 - math.exp(-dt * 20.0)
                particle.x += (target_x - particle.x) * follow
                particle.y += (target_y - particle.y) * follow
            else:
                particle.x, particle.y = target_x, target_y

    def draw(
        self,
        surface: pygame.Surface,
        glow_surface: pygame.Surface,
        trail_surface: pygame.Surface,
        now: float,
    ) -> None:
        width, height = surface.get_size()
        core_blits: list[tuple[pygame.Surface, tuple[int, int]]] = []
        glow_blits: list[tuple[pygame.Surface, tuple[int, int]]] = []
        for index, particle in enumerate(self.particles):
            x, y = round(particle.x), round(particle.y)
            if x < -5 or y < -5 or x >= width + 5 or y >= height + 5:
                continue

            flicker = 0.88 + 0.12 * math.sin(now * 4.2 + particle.phase)
            level = round(flicker * 8) / 8
            color = tuple(max(0, min(255, round(channel * level))) for channel in particle.color)
            if particle.has_trail and math.hypot(particle.x - particle.previous_x, particle.y - particle.previous_y) > 0.55:
                trail_color = (*color, 24)
                pygame.draw.aaline(
                    trail_surface,
                    trail_color,
                    (round(particle.previous_x), round(particle.previous_y)),
                    (x, y),
                )
            is_dark = max(particle.color) < 80
            if index % 3 == 0 and not is_dark:
                glow_blits.append((_glow_sprite(color, particle.radius), (x - particle.radius - 3, y - particle.radius - 3)))
            core_blits.append((_core_sprite(color, particle.radius), (x - particle.radius, y - particle.radius)))
        surface.blits(core_blits)
        glow_surface.blits(glow_blits)


def make_static_ar_background(size: tuple[int, int]) -> pygame.Surface:
    """Build a quiet static stand-in for camera video when no camera is present."""
    width, height = size
    background = pygame.Surface(size)
    top = (64, 68, 77)
    bottom = (12, 19, 26)
    for y in range(height):
        progress = y / max(1, height - 1)
        color = tuple(round(a + (b - a) * progress) for a, b in zip(top, bottom))
        pygame.draw.line(background, color, (0, y), (width, y))

    room = pygame.Surface(size, pygame.SRCALPHA)
    pygame.draw.rect(room, (20, 27, 35, 75), pygame.Rect(round(width * 0.09), round(height * 0.20), round(width * 0.82), round(height * 0.53)), border_radius=18)
    pygame.draw.rect(room, (155, 169, 184, 18), pygame.Rect(round(width * 0.13), round(height * 0.23), round(width * 0.74), round(height * 0.43)), width=2, border_radius=12)
    pygame.draw.rect(room, (8, 13, 18, 112), pygame.Rect(0, round(height * 0.80), width, round(height * 0.20)))
    for index, (cx, cy, radius) in enumerate(((0.20, 0.16, 9), (0.78, 0.13, 7), (0.55, 0.08, 4))):
        pygame.draw.circle(room, (191, 203, 220, 34 - index * 6), (round(width * cx), round(height * cy)), radius)
    background.blit(room, (0, 0))
    return background
