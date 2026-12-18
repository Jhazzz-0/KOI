"""Independent fish motion, spacing and the invisible interaction point."""

from __future__ import annotations

import math
import random

from .fish import Koi


class PondSimulation:
    MIN_FISH = 6
    MAX_FISH = 20

    def __init__(self, size: tuple[int, int], fish_count: int = 12, seed: int = 37) -> None:
        self.size = size
        self.random = random.Random(seed)
        self.fish: list[Koi] = []
        self._next_seed = 1
        self.time = 0.0
        self.attractor: tuple[float, float] | None = None
        self.wanted_strength = 0.0
        self.strength = 0.0
        self.slot_angles: list[float] | None = None
        self.slot_rings: list[int] | None = None
        self._create_school(max(self.MIN_FISH, min(self.MAX_FISH, fish_count)))

    def _create_school(self, count: int) -> None:
        width, height = self.size
        short_side = min(width, height)
        while len(self.fish) < count:
            index = len(self.fish)
            length = self.random.uniform(short_side * 0.13, short_side * 0.17)
            margin = min(length * 0.72, min(width, height) * 0.45)
            point = None
            for _ in range(180):
                x = self.random.uniform(margin, max(margin, width - margin))
                y = self.random.uniform(margin, max(margin, height - margin))
                if all(math.dist((x, y), (old.x, old.y)) > (length + old.length) * 0.62 + 4.0 for old in self.fish):
                    point = (x, y)
                    break
            if point is None:
                # Dense layouts use a jittered grid fallback instead of putting
                # several fish on one circular fallback track.
                columns = max(1, math.ceil(math.sqrt(count * width / max(1, height))))
                rows = math.ceil(count / columns)
                col, row = index % columns, index // columns
                cell_width = max(1.0, (width - 2 * margin) / columns)
                cell_height = max(1.0, (height - 2 * margin) / rows)
                point = (
                    margin + (col + 0.5) * cell_width + self.random.uniform(-0.08, 0.08) * cell_width,
                    margin + (row + 0.5) * cell_height + self.random.uniform(-0.08, 0.08) * cell_height,
                )
                point = (
                    max(margin, min(width - margin, point[0])),
                    max(margin, min(height - margin, point[1])),
                )
            x, y = point
            heading = self.random.uniform(-math.pi, math.pi)
            speed = length * self.random.uniform(0.29, 0.39)
            fish = Koi(x, y, length, heading, self._next_seed, speed=speed)
            self._next_seed += 1
            self.fish.append(fish)

    def set_fish_count(self, count: int) -> int:
        """Set the school size within the supported 6–20 fish range."""
        count = max(self.MIN_FISH, min(self.MAX_FISH, int(count)))
        if count < len(self.fish):
            del self.fish[count:]
        elif count > len(self.fish):
            self._create_school(count)
        if self.attractor is not None:
            self._assign_slots(self.attractor)
        else:
            self.slot_angles = None
            self.slot_rings = None
        return len(self.fish)

    def resize(self, size: tuple[int, int]) -> None:
        old_width, old_height = self.size
        width, height = size
        scale_x = width / max(1, old_width)
        scale_y = height / max(1, old_height)
        scale = min(scale_x, scale_y)
        for fish in self.fish:
            fish.x *= scale_x
            fish.y *= scale_y
            fish.length *= scale
            fish.base_speed *= scale
            fish.speed *= scale
            fish.velocity_x *= scale
            fish.velocity_y *= scale
            fish._width_cache.clear()
        if self.attractor is not None:
            self.attractor = (self.attractor[0] * scale_x, self.attractor[1] * scale_y)
        self.size = size

    def set_attractor(self, point: tuple[float, float] | None) -> None:
        if point is None:
            self.wanted_strength = 0.0
            return
        width, height = self.size
        mean_length = sum(fish.length for fish in self.fish) / max(1, len(self.fish))
        margin = mean_length * 0.72
        point = (
            max(margin, min(width - margin, point[0])),
            max(margin, min(height - margin, point[1])),
        )
        if self.wanted_strength == 0.0 or self.slot_angles is None:
            self._assign_slots(point)
        self.attractor = point
        self.wanted_strength = 1.0

    def _assign_slots(self, point: tuple[float, float]) -> None:
        """Preserve fish order around the hand so they do not cross through it."""
        count = len(self.fish)
        if count == 0:
            return
        ordered = sorted(
            range(count),
            key=lambda index: math.atan2(self.fish[index].y - point[1], self.fish[index].x - point[0]),
        )
        base = math.atan2(self.fish[ordered[0]].y - point[1], self.fish[ordered[0]].x - point[0])
        self.slot_angles = [0.0] * count
        ring_count = 2 if count <= 10 else 3
        ring_count = min(ring_count, max(1, count // 3))
        ring_weights = [1.15, 1.95, 2.70][:ring_count]
        ring_counts = [min(3, count // ring_count)] * ring_count
        remaining = count - sum(ring_counts)
        weight_sum = sum(ring_weights)
        quotas = [remaining * weight / weight_sum for weight in ring_weights]
        for ring, quota in enumerate(quotas):
            ring_counts[ring] += math.floor(quota)
        while sum(ring_counts) < count:
            ring = max(range(ring_count), key=lambda idx: quotas[idx] - math.floor(quotas[idx]))
            ring_counts[ring] += 1
            quotas[ring] = math.floor(quotas[ring])

        # Spread each ring around the full circle while keeping the larger rings
        # proportionally more populated.
        placed_per_ring = [0] * ring_count
        ring_for_rank: list[int] = []
        for _ in range(count):
            available = [idx for idx in range(ring_count) if placed_per_ring[idx] < ring_counts[idx]]
            ring = min(available, key=lambda idx: (placed_per_ring[idx] + 0.5) / ring_counts[idx])
            ring_for_rank.append(ring)
            placed_per_ring[ring] += 1

        self.slot_rings = [0] * count
        for rank, fish_index in enumerate(ordered):
            self.slot_angles[fish_index] = base + math.tau * rank / count
            self.slot_rings[fish_index] = ring_for_rank[rank]

    def update(self, dt: float) -> None:
        dt = max(0.0, min(float(dt), 0.1))
        self.time += dt
        change_rate = 2.75 if self.wanted_strength else 0.95
        blend = 1.0 - math.exp(-dt * change_rate)
        self.strength += (self.wanted_strength - self.strength) * blend
        if self.wanted_strength == 0.0 and self.strength < 0.002:
            self.slot_angles = None
            self.slot_rings = None
            self.attractor = None

        count = len(self.fish)
        goals: list[tuple[float, float] | None] = [None] * count
        orbit_center = self.attractor
        if self.attractor is not None and self.strength > 0.002:
            width, height = self.size
            mean_length = sum(fish.length for fish in self.fish) / max(1, count)
            edge_padding = mean_length * 0.72
            room = max(0.0, min(width * 0.5 - edge_padding, height * 0.5 - edge_padding))
            outer_radius = min(mean_length * 2.55, min(width, height) * 0.40, room / 1.04)
            center_margin = edge_padding + outer_radius * 1.04
            low_x, high_x = center_margin, width - center_margin
            low_y, high_y = center_margin, height - center_margin
            orbit_center = (
                width * 0.5 if low_x > high_x else max(low_x, min(high_x, self.attractor[0])),
                height * 0.5 if low_y > high_y else max(low_y, min(high_y, self.attractor[1])),
            )
            ring_count = max(self.slot_rings, default=0) + 1 if self.slot_rings else (2 if count <= 10 else 3)
            ring_factors = {1: (1.0,), 2: (0.46, 1.0), 3: (0.43, 0.72, 1.0)}[ring_count]
            for index, fish in enumerate(self.fish):
                wobble = 1.0 + 0.035 * math.sin(self.time * 0.34 + index * 1.7)
                ring = self.slot_rings[index] if self.slot_rings is not None else index % ring_count
                radius = outer_radius * ring_factors[ring]
                angle = self.slot_angles[index] if self.slot_angles is not None else math.tau * index / count
                angle += self.time * 0.10 + 0.13 * math.sin(self.time * 0.22 + index * 0.9)
                goals[index] = (
                    orbit_center[0] + math.cos(angle) * radius * wobble,
                    orbit_center[1] + math.sin(angle) * radius * wobble,
                )

        separation = [[0.0, 0.0] for _ in self.fish]
        for first_index, first in enumerate(self.fish):
            for second_index in range(first_index + 1, count):
                second = self.fish[second_index]
                dx = first.x - second.x
                dy = first.y - second.y
                distance = math.hypot(dx, dy)
                if distance < 0.001:
                    angle = (first_index * 1.9 + second_index * 2.7) % math.tau
                    dx, dy = math.cos(angle) * 0.01, math.sin(angle) * 0.01
                    distance = 0.01
                ux, uy = dx / distance, dy / distance
                first_radius = _body_radius(first, ux, uy)
                second_radius = _body_radius(second, ux, uy)
                body_clearance = first_radius + second_radius
                threshold = body_clearance + max(8.0, (first.length + second.length) * 0.14)
                if distance < threshold:
                    weight = min(1.0, (threshold - distance) / max(1.0, threshold - body_clearance))
                    separation[first_index][0] += ux * weight
                    separation[first_index][1] += uy * weight
                    separation[second_index][0] -= ux * weight
                    separation[second_index][1] -= uy * weight

        for force in separation:
            magnitude = math.hypot(*force)
            if magnitude > 2.5:
                force[0] *= 2.5 / magnitude
                force[1] *= 2.5 / magnitude

        for index, fish in enumerate(self.fish):
            fish.advance(dt, self.size, goals[index], self.strength, tuple(separation[index]), orbit_center)
        self._resolve_overlaps(dt)

    def _resolve_overlaps(self, dt: float) -> None:
        """Apply small, frame-scaled corrections and keep bodies inside the pond."""
        for _ in range(2):
            corrections = [[0.0, 0.0] for _ in self.fish]
            for first_index, first in enumerate(self.fish):
                for second_index in range(first_index + 1, len(self.fish)):
                    second = self.fish[second_index]
                    dx = first.x - second.x
                    dy = first.y - second.y
                    distance = math.hypot(dx, dy)
                    if distance < 0.001:
                        angle = (first_index * 1.9 + second_index * 2.7) % math.tau
                        dx, dy = math.cos(angle) * 0.01, math.sin(angle) * 0.01
                        distance = 0.01
                    ux, uy = dx / distance, dy / distance
                    first_radius = _body_radius(first, ux, uy)
                    second_radius = _body_radius(second, ux, uy)
                    penetration = first_radius + second_radius + 3.0 - distance
                    if penetration > 0.0:
                        correction = penetration * 0.25
                        corrections[first_index][0] += ux * correction
                        corrections[first_index][1] += uy * correction
                        corrections[second_index][0] -= ux * correction
                        corrections[second_index][1] -= uy * correction
            for fish, (dx, dy) in zip(self.fish, corrections):
                length = math.hypot(dx, dy)
                limit = min(fish.length * 0.035, fish.base_speed * 1.35 * dt * 0.65)
                if length > limit > 0.0:
                    dx *= limit / length
                    dy *= limit / length
                fish.x += dx
                fish.y += dy

        width, height = self.size
        for fish in self.fish:
            margin_x = min(fish.length * 0.72, width * 0.45)
            margin_y = min(fish.length * 0.72, height * 0.45)
            if fish.x < margin_x:
                fish.x = margin_x
                if fish.velocity_x < 0.0:
                    fish.velocity_x *= -0.25
            elif fish.x > width - margin_x:
                fish.x = width - margin_x
                if fish.velocity_x > 0.0:
                    fish.velocity_x *= -0.25
            if fish.y < margin_y:
                fish.y = margin_y
                if fish.velocity_y < 0.0:
                    fish.velocity_y *= -0.25
            elif fish.y > height - margin_y:
                fish.y = height - margin_y
                if fish.velocity_y > 0.0:
                    fish.velocity_y *= -0.25
            fish.speed = math.hypot(fish.velocity_x, fish.velocity_y)

    def draw(self, surface, shadow_color: tuple[int, int, int] = (7, 16, 20)) -> None:
        # A stable painter order keeps the scene calm as fish pass one another.
        for fish in sorted(self.fish, key=lambda item: item.y):
            fish.draw(surface, shadow_color=shadow_color)


def _body_radius(fish: Koi, ux: float, uy: float) -> float:
    forward = abs(math.cos(fish.heading) * ux + math.sin(fish.heading) * uy)
    forward = min(1.0, max(0.0, forward))
    across = math.sqrt(max(0.0, 1.0 - forward * forward))
    return math.hypot(fish.length * 0.60 * forward, fish.length * 0.20 * across)

