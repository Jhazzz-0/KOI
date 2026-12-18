import math
import unittest

from koi.particle_koi import ParticleKoi


class ParticleKoiTests(unittest.TestCase):
    def test_body_fins_and_tail_are_populated_by_particles(self):
        koi = ParticleKoi(420, 300, 190, 0.2, 31)
        kinds = {
            "body": sum(particle.kind == "body" for particle in koi.particles),
            "fin": sum(particle.kind in ("fin", "pectoral") for particle in koi.particles),
            "tail": sum(particle.kind == "tail" for particle in koi.particles),
        }
        self.assertGreaterEqual(kinds["body"], 500)
        self.assertGreaterEqual(kinds["fin"], 110)
        self.assertGreaterEqual(kinds["tail"], 72)
        self.assertGreaterEqual(len(koi.particles), 800)
        self.assertFalse(koi.formed)

    def test_formation_takes_time_and_the_formed_koi_keeps_swimming(self):
        koi = ParticleKoi(420, 300, 190, 0.2, 31)
        initial_particle_positions = [(particle.x, particle.y) for particle in koi.particles]
        for _ in range(30):
            koi.update(1 / 30, (840, 600))
        self.assertFalse(koi.formed)
        self.assertGreater(koi.formation_progress, 0.40)
        self.assertTrue(any(math.dist(before, (particle.x, particle.y)) > 1.0 for before, particle in zip(initial_particle_positions, koi.particles)))

        for _ in range(35):
            koi.update(1 / 30, (840, 600))
        self.assertTrue(koi.formed)
        formed_position = (koi.body.x, koi.body.y)
        tail = next(particle for particle in koi.particles if particle.kind == "tail")
        tail_target = koi._target(tail)
        for _ in range(90):
            koi.update(1 / 30, (840, 600))
        self.assertGreater(math.dist(formed_position, (koi.body.x, koi.body.y)), 5.0)
        self.assertGreater(math.dist(tail_target, koi._target(tail)), 1.0)


if __name__ == "__main__":
    unittest.main()
