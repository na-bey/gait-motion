"""With +Y up and +Z forward, the chest tilts forward."""
import math
import unittest
from generate import LENGTH, SPINE, matvec, mul, pose, rotation


class LeanChecks(unittest.TestCase):
    def test_forward_lean(self):
        for mode, n in LENGTH.items():
            for i in range(n):
                with self.subTest(mode=mode, frame=i):
                    _, local, metrics = pose(i, mode)
                    world = rotation()
                    for name in ('hips', *SPINE):
                        world = mul(world, rotation(*reversed(local[name])))
                    _, y, z = matvec(world, (0., 1., 0.))
                    pitch = math.degrees(math.atan2(z, y))
                    # The sagittal projection differs slightly during yaw/roll.
                    upper_run = metrics[1]
                    self.assertAlmostEqual(pitch, 3.0 + 4.5 * upper_run, delta=0.1)
