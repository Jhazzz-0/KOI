"""Procedural, top-down koi geometry and animation."""

from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_left
import math
import random
from typing import Iterable

import pygame
import pygame.gfxdraw


Vec = tuple[float, float]
_BODY_PROFILE = (
    (0.00, 0.020), (0.08, 0.043), (0.18, 0.083), (0.31, 0.119),
    (0.46, 0.139), (0.58, 0.137), (0.69, 0.121), (0.79, 0.100),
    (0.88, 0.080), (0.95, 0.057), (0.985, 0.033), (1.00, 0.012),
)
_BODY_PROFILE_Q = tuple(point[0] for point in _BODY_PROFILE)


def _mix(a: float, b: float, amount: float) -> float:
    return a + (b - a) * amount


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _color_mix(a: tuple[int, int, int], b: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    return tuple(round(_mix(x, y, amount)) for x, y in zip(a, b))


@dataclass(frozen=True)
class Marking:
    q: float
    side: float
    length: float
    width: float
    color: tuple[int, int, int]
    seed: int
    outline: tuple[tuple[float, float], ...]


class Koi:
    """A koi whose spine, fins and tail are redrawn in their curved pose."""

    def __init__(
        self,
        x: float,
        y: float,
        length: float,
        heading: float,
        seed: int,
        *,
        speed: float | None = None,
    ) -> None:
        self.x = x
        self.y = y
        self.length = length
        self.heading = heading
        self.speed = speed if speed is not None else length * 0.34
        self.base_speed = self.speed
        self.velocity_x = math.cos(heading) * self.speed
        self.velocity_y = math.sin(heading) * self.speed
        self.turn = 0.0
        self.phase = seed * 1.73
        self.seed = seed
        self.random = random.Random(seed)
        self.pattern = seed % 12
        self.body = _color_mix((248, 241, 221), (235, 234, 222), self.random.random())
        self.outline = (47, 52, 52)
        self._width_cache: dict[float, float] = {}
        self.markings = self._make_markings()
        self.fin_phase = self.random.random() * math.tau
        self.wander_heading = heading
        self.wander_timer = self.random.uniform(0.4, 2.4)
        self._draw_point_cache: dict[tuple[object, ...], Vec] | None = None
        self._draw_basis: tuple[Vec, Vec] | None = None

    def advance(
        self,
        dt: float,
        size: tuple[int, int],
        goal: Vec | None,
        goal_strength: float,
        separation: Vec,
        orbit_center: Vec | None = None,
    ) -> None:
        """Steer with bounded acceleration, smooth arrival and a soft body bend."""
        dt = max(0.0, dt)
        if dt == 0.0:
            return
        self.wander_timer -= dt
        if self.wander_timer <= 0.0:
            self.wander_heading = (self.wander_heading + self.random.uniform(-0.72, 0.72)) % math.tau
            self.wander_timer = self.random.uniform(1.7, 3.8)

        cruise_factor = 0.88 + 0.045 * math.sin(self.phase * 0.31 + self.seed)
        cruise_speed = self.base_speed * cruise_factor
        desired_x = math.cos(self.wander_heading) * cruise_speed
        desired_y = math.sin(self.wander_heading) * cruise_speed
        width, height = size
        margin = max(1.0, self.length * 0.72)
        edge_x = 0.0
        edge_y = 0.0
        if self.x < margin:
            edge_x += _clamp((margin - self.x) / margin)
        elif self.x > width - margin:
            edge_x -= _clamp((self.x - (width - margin)) / margin)
        if self.y < margin:
            edge_y += _clamp((margin - self.y) / margin)
        elif self.y > height - margin:
            edge_y -= _clamp((self.y - (height - margin)) / margin)

        # Keep avoidance outside the goal blend so attraction can never switch
        # collision or wall steering off when the hand is fully detected.
        avoidance_x = edge_x * self.base_speed * 1.55
        avoidance_y = edge_y * self.base_speed * 1.55

        # Separation is a capped velocity bias. It changes direction early,
        # before bodies overlap, without letting many neighbors create a spike.
        separation_length = math.hypot(*separation)
        if separation_length > 1e-6:
            separation_gain = min(1.1, separation_length * 0.72)
            avoidance_x += separation[0] / separation_length * self.base_speed * separation_gain
            avoidance_y += separation[1] / separation_length * self.base_speed * separation_gain

        if goal is not None and goal_strength > 0.001:
            gx, gy = goal[0] - self.x, goal[1] - self.y
            goal_distance = math.hypot(gx, gy)
            if goal_distance > 1e-6:
                arrival_radius = self.length * 0.42
                stopping_distance = max(0.0, goal_distance - arrival_radius)
                max_acceleration = self.base_speed * 1.45
                approach_speed = min(
                    self.base_speed * 1.30,
                    math.sqrt(2.0 * max_acceleration * stopping_distance),
                )
                attraction_x = gx / goal_distance * approach_speed
                attraction_y = gy / goal_distance * approach_speed

                # Gentle tangential motion keeps the school swimming around the
                # palm after arriving instead of stopping on fixed points.
                if orbit_center is not None:
                    rx = self.x - orbit_center[0]
                    ry = self.y - orbit_center[1]
                    radius = math.hypot(rx, ry)
                    if radius > 1e-6:
                        orbit_speed = self.base_speed * 0.36
                        attraction_x += -ry / radius * orbit_speed
                        attraction_y += rx / radius * orbit_speed
                strength = _clamp(goal_strength)
                desired_x = _mix(desired_x, attraction_x, strength)
                desired_y = _mix(desired_y, attraction_y, strength)

        desired_x += avoidance_x
        desired_y += avoidance_y

        max_speed = self.base_speed * 1.35
        desired_speed = math.hypot(desired_x, desired_y)
        if desired_speed > max_speed:
            desired_x *= max_speed / desired_speed
            desired_y *= max_speed / desired_speed

        # This is about 1.7x the old free-swim turning acceleration. Limiting
        # the velocity delta prevents snaps when goals or detections change.
        max_acceleration = self.base_speed * 1.45
        acceleration_x = desired_x - self.velocity_x
        acceleration_y = desired_y - self.velocity_y
        acceleration = math.hypot(acceleration_x, acceleration_y)
        if acceleration > max_acceleration:
            acceleration_x *= max_acceleration / acceleration
            acceleration_y *= max_acceleration / acceleration
        self.velocity_x += acceleration_x * dt
        self.velocity_y += acceleration_y * dt

        self.speed = math.hypot(self.velocity_x, self.velocity_y)
        if self.speed > max_speed:
            scale = max_speed / self.speed
            self.velocity_x *= scale
            self.velocity_y *= scale
            self.speed = max_speed

        if self.speed > self.base_speed * 0.08:
            target_heading = math.atan2(self.velocity_y, self.velocity_x)
        else:
            target_heading = math.atan2(desired_y, desired_x)
        heading_delta = (target_heading - self.heading + math.pi) % math.tau - math.pi
        max_turn = 1.12 + min(0.24, separation_length * 0.04)
        turn_step = _clamp(heading_delta, -max_turn * dt, max_turn * dt)
        self.turn = _clamp(turn_step / max(max_turn * dt, 1e-6), -1.0, 1.0)
        self.heading = (self.heading + turn_step) % math.tau

        self.x += self.velocity_x * dt
        self.y += self.velocity_y * dt
        self.phase = (self.phase + dt * (5.6 + self.speed / max(self.length, 1) * 4.8)) % math.tau
        self.fin_phase = (self.fin_phase + dt * 1.9) % math.tau

    def _make_markings(self) -> list[Marking]:
        rng = random.Random(self.seed * 7919 + 31)
        orange = ((236, 76, 45), (239, 93, 47), (220, 68, 47), (246, 105, 59))
        ink = ((31, 35, 38), (41, 43, 45), (23, 32, 36))
        counts = ((2, 1), (3, 1), (2, 2), (3, 0), (1, 2), (3, 2))
        variant = self.pattern % len(counts)
        orange_count, black_count = counts[variant]
        markings: list[Marking] = []

        def make_mark(q: float, side: float, length: float, width: float, color: tuple[int, int, int], seed: int) -> Marking:
            outline: list[tuple[float, float]] = []
            for index in range(24):
                angle = math.tau * index / 24
                irregular = 1.0 + 0.075 * math.sin(angle * 3 + seed) + 0.035 * math.sin(angle * 5 - seed * 0.7)
                point_q = q + math.cos(angle) * length * 0.5 * irregular
                point_side = _clamp(side + math.sin(angle) * width * 0.5 * irregular, -0.88, 0.88)
                outline.append((point_q, point_side))
            return Marking(q, side, length, width, color, seed, tuple(outline))
        # The head patch differs by fish: a cap, a saddle or a broken blaze.
        head_forms = (
            (0.87, 0.0, 0.15, 0.72),
            (0.76, 0.14, 0.19, 0.54),
            (0.91, -0.19, 0.12, 0.42),
            (0.82, -0.08, 0.16, 0.70),
            (0.73, 0.23, 0.13, 0.60),
            (0.88, 0.14, 0.12, 0.48),
        )
        q, side, length, width = head_forms[variant]
        markings.append(make_mark(q, side, length, width, orange[variant % len(orange)], self.seed + 11))
        for index in range(max(0, orange_count - 1)):
            q = rng.uniform(0.34, 0.72)
            side = rng.choice((-1, 1)) * rng.uniform(0.12, 0.38)
            markings.append(make_mark(q, side, rng.uniform(0.18, 0.32), rng.uniform(0.76, 1.18), orange[rng.randrange(len(orange))], self.seed + 30 + index))
        for index in range(black_count):
            q = rng.uniform(0.2, 0.8)
            side = rng.uniform(-0.42, 0.42)
            markings.append(make_mark(q, side, rng.uniform(0.085, 0.15), rng.uniform(0.52, 0.88), ink[rng.randrange(len(ink))], self.seed + 90 + index))
        return markings

    def width_at(self, q: float) -> float:
        """Half-width of the body at a point from tail (0) to nose (1)."""
        q = _clamp(q, 0.0, 1.0)
        cached = self._width_cache.get(q)
        if cached is not None:
            return cached
        index = bisect_left(_BODY_PROFILE_Q, q)
        if index <= 0:
            width = _BODY_PROFILE[0][1] * self.length
        elif index >= len(_BODY_PROFILE):
            width = _BODY_PROFILE[-1][1] * self.length
        else:
            q0, w0 = _BODY_PROFILE[index - 1]
            q1, w1 = _BODY_PROFILE[index]
            t = (q - q0) / (q1 - q0)
            eased = t * t * (3.0 - 2.0 * t)
            width = _mix(w0, w1, eased) * self.length
        self._width_cache[q] = width
        return width

    def point(self, q: float, side: float = 0.0, *, animated: bool = True) -> Vec:
        """Map body coordinates onto the animated spine."""
        cache = self._draw_point_cache
        key = ("side", q, side, animated)
        if cache is not None and key in cache:
            return cache[key]
        point = self.point_offset(q, side * self.width_at(q) / self.length, animated=animated)
        if cache is not None:
            cache[key] = point
        return point

    def point_offset(self, q: float, lateral: float, *, animated: bool = True) -> Vec:
        """Map a point in body-length units onto the animated spine."""
        cache = self._draw_point_cache
        key = ("offset", q, lateral, animated)
        if cache is not None and key in cache:
            return cache[key]
        if self._draw_basis is None:
            angle = self.heading
            forward = (math.cos(angle), math.sin(angle))
            normal = (-forward[1], forward[0])
        else:
            forward, normal = self._draw_basis
        q_tail = _clamp(q, -0.24, 1.0)
        along = (q_tail - 0.5) * self.length
        tail_weight = max(0.0, 0.88 - q_tail) / 0.88
        if animated:
            wave = math.sin(self.phase - q_tail * 6.7) * (tail_weight ** 1.55) * self.length * 0.043
            wave += self.turn * (tail_weight ** 1.35) * self.length * 0.075
        else:
            wave = 0.0
        across = lateral * self.length + wave
        point = (
            self.x + forward[0] * along + normal[0] * across,
            self.y + forward[1] * along + normal[1] * across,
        )
        if cache is not None:
            cache[key] = point
        return point

    def body_outline(self, *, animated: bool = True) -> list[tuple[int, int]]:
        upper = [self.point(q, -1.0, animated=animated) for q in _frange(0.015, 0.995, 0.03)]
        lower = [self.point(q, 1.0, animated=animated) for q in _frange(0.995, 0.015, -0.03)]
        return [(round(x), round(y)) for x, y in upper + lower]

    def draw(
        self,
        surface: pygame.Surface,
        *,
        shadows: bool = True,
        shadow_color: tuple[int, int, int] = (7, 16, 20),
    ) -> None:
        """Draw the full fish directly in screen coordinates."""
        angle = self.heading
        self._draw_basis = ((math.cos(angle), math.sin(angle)), (-math.sin(angle), math.cos(angle)))
        self._draw_point_cache = {}
        body = self.body_outline()
        if shadows:
            shadow_points = [(x + 4, y + 5) for x, y in body]
            pygame.gfxdraw.filled_polygon(surface, shadow_points, shadow_color)

        self._draw_tail(surface)
        self._draw_fins(surface)

        pygame.gfxdraw.filled_polygon(surface, body, self.body)
        pygame.gfxdraw.aapolygon(surface, body, (183, 185, 174))
        pygame.draw.aalines(surface, (183, 185, 174), True, body)

        self._draw_scales(surface)
        for marking in self.markings:
            self._draw_marking(surface, marking)

        self._draw_gills(surface)
        self._draw_eyes(surface)
        self._draw_lateral_highlight(surface)
        self._draw_point_cache = None
        self._draw_basis = None

    def _draw_marking(self, surface: pygame.Surface, mark: Marking) -> None:
        points = [tuple(round(v) for v in self.point(q, side)) for q, side in mark.outline]
        pygame.gfxdraw.filled_polygon(surface, points, mark.color)
        pygame.gfxdraw.aapolygon(surface, points, mark.color)

    def _draw_tail(self, surface: pygame.Surface) -> None:
        flap = math.sin(self.phase * 1.15) * 0.026
        local_path = (
            ((0.13, -0.030), (0.08, -0.075), (0.005, -0.145), (-0.08, -0.180)),
            ((-0.08, -0.180), (-0.165, -0.205), (-0.105, -0.075), (-0.075, 0.0)),
            ((-0.075, 0.0), (-0.105, 0.075), (-0.165, 0.205), (-0.08, 0.180)),
            ((-0.08, 0.180), (0.005, 0.145), (0.08, 0.075), (0.13, 0.030)),
        )
        tail_coords: list[tuple[float, float]] = []
        for segment in local_path:
            tail_coords.extend(_bezier2(*segment, steps=10)[:-1])
        points = [self._tail_point(q, side, flap) for q, side in tail_coords]
        poly = [(round(x), round(y)) for x, y in points]
        pygame.gfxdraw.filled_polygon(surface, poly, (238, 223, 204))
        pygame.gfxdraw.aapolygon(surface, poly, (179, 174, 164))
        for side in (-0.65, -0.32, 0.0, 0.32, 0.65):
            p1 = tuple(round(v) for v in self._tail_point(0.105, side * 0.07, flap))
            p2 = tuple(round(v) for v in self._tail_point(-0.10, side * 0.14, flap))
            pygame.draw.aaline(surface, (181, 179, 166), p1, p2)

    def _tail_point(self, q: float, side: float, flap: float) -> Vec:
        return self._point_with_tail_flap(q, side, flap)

    def _point_with_tail_flap(self, q: float, lateral: float, flap: float) -> Vec:
        if self._draw_basis is None:
            angle = self.heading
            forward = (math.cos(angle), math.sin(angle))
            normal = (-forward[1], forward[0])
        else:
            forward, normal = self._draw_basis
        along = (q - 0.5) * self.length
        tail_weight = _clamp((0.16 - q) / 0.33)
        wave = math.sin(self.phase - q * 6.7) * self.length * 0.043 * tail_weight
        wave += flap * self.length * tail_weight
        across = lateral * self.length + wave
        return (self.x + forward[0] * along + normal[0] * across, self.y + forward[1] * along + normal[1] * across)

    def _draw_fins(self, surface: pygame.Surface) -> None:
        beat = math.sin(self.phase * 1.7 + self.fin_phase) * 0.035
        fin_color = (239, 226, 205)
        rib_color = (174, 172, 160)
        # Paired pectoral fins fan outward and slightly behind the gills.
        for side_sign in (-1, 1):
            s = side_sign
            root = (0.66, 0.068 * s)
            leading = _bezier2(root, (0.59, 0.125 * s), (0.53, (0.20 + beat) * s), (0.47, (0.185 + beat) * s), 7)
            trailing = _bezier2((0.47, (0.185 + beat) * s), (0.45, (0.15 + beat) * s), (0.47, 0.11 * s), (0.51, 0.10 * s), 5)
            fin = [self.point_offset(q, lateral) for q, lateral in (leading + trailing)]
            poly = [tuple(map(round, p)) for p in fin]
            pygame.gfxdraw.filled_polygon(surface, poly, (230, 221, 205))
            pygame.gfxdraw.aapolygon(surface, poly, rib_color)
            root_pixel = tuple(map(round, self.point_offset(*root)))
            for t in (0.22, 0.42, 0.62, 0.82):
                endpoint = self.point_offset(0.47 + t * 0.04, (0.185 - t * 0.06 + beat) * s)
                pygame.draw.aaline(surface, rib_color, root_pixel, tuple(map(round, endpoint)))

        # Narrow dorsal and anal fins sit on the center line, not beside the fish.
        for q in (0.53, 0.20):
            fin = [
                self.point_offset(q + 0.065, -0.008),
                self.point_offset(q + 0.005, -0.026),
                self.point_offset(q - 0.060, -0.019),
                self.point_offset(q - 0.05, 0.0),
            ]
            poly = [tuple(map(round, point)) for point in fin]
            pygame.gfxdraw.filled_polygon(surface, poly, fin_color)
            pygame.gfxdraw.aapolygon(surface, poly, rib_color)
            for t in (0.25, 0.5, 0.75):
                rib_start = self.point_offset(q + 0.048 - t * 0.018, -0.007)
                tip = self.point_offset(q - 0.052 + t * 0.014, -0.019)
                pygame.draw.aaline(surface, rib_color, tuple(map(round, rib_start)), tuple(map(round, tip)))

    def _draw_gills(self, surface: pygame.Surface) -> None:
        for sign in (-1, 1):
            points = [self.point(q, sign * side) for q, side in ((0.74, 0.48), (0.68, 0.57), (0.60, 0.60), (0.54, 0.55))]
            pygame.draw.aalines(surface, (139, 126, 112), False, [(round(x), round(y)) for x, y in points])

    def _draw_scales(self, surface: pygame.Surface) -> None:
        """Fine, restrained scale arcs add texture without making a grid."""
        for sign in (-1, 1):
            for q in (0.34, 0.42, 0.50, 0.58, 0.66):
                points = (
                    self.point(q - 0.024, sign * 0.26),
                    self.point(q - 0.004, sign * 0.43),
                    self.point(q + 0.022, sign * 0.58),
                )
                pygame.draw.aalines(surface, (199, 193, 177), False, [(round(x), round(y)) for x, y in points])

    def _draw_eyes(self, surface: pygame.Surface) -> None:
        for sign in (-1, 1):
            x, y = self.point(0.91, 0.63 * sign)
            radius = max(2, round(self.length * 0.014))
            pygame.draw.circle(surface, (30, 32, 35), (round(x), round(y)), radius)
            pygame.draw.circle(surface, (250, 245, 228), (round(x - radius * 0.28), round(y - radius * 0.3)), max(1, radius // 3))

    def _draw_lateral_highlight(self, surface: pygame.Surface) -> None:
        points = [self.point(q, -0.04) for q in _frange(0.2, 0.76, 0.045)]
        pygame.draw.aalines(surface, (255, 250, 232), False, [(round(x), round(y)) for x, y in points])


def _frange(start: float, stop: float, step: float) -> Iterable[float]:
    value = start
    if step > 0:
        while value <= stop:
            yield value
            value += step
    else:
        while value >= stop:
            yield value
            value += step


def _bezier2(
    start: tuple[float, float],
    control1: tuple[float, float],
    control2: tuple[float, float],
    end: tuple[float, float],
    steps: int = 12,
) -> list[tuple[float, float]]:
    points = []
    for index in range(steps + 1):
        t = index / steps
        inverse = 1.0 - t
        points.append((
            inverse ** 3 * start[0] + 3 * inverse ** 2 * t * control1[0] + 3 * inverse * t ** 2 * control2[0] + t ** 3 * end[0],
            inverse ** 3 * start[1] + 3 * inverse ** 2 * t * control1[1] + 3 * inverse * t ** 2 * control2[1] + t ** 3 * end[1],
        ))
    return points

