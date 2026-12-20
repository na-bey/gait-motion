import math
import unittest
from gait import angles, hip_height, solve_knee, timing


class GaitTests(unittest.TestCase):
    def test_geometry(self):
        for flex in (0, 5, 16, 45, 63, 99, 123):
            for x in (-140, 0, 140):
                ankle = (x, 95)
                hip = (0, hip_height(0, ankle, 400, 365, flex))
                knee = solve_knee(hip, ankle, 400, 365)
                self.assertAlmostEqual(math.dist(hip, knee), 400)
                self.assertAlmostEqual(math.dist(knee, ankle), 365)
                self.assertAlmostEqual(angles(hip, knee, ankle, (1, 0)).knee, flex, places=4)

    def test_heel_rise(self):
        a, b = map(math.radians, (24, 7))
        k = (math.sin(a), math.cos(a))
        out = angles((k[0], k[1]+1), k, (0, 0), (math.cos(b), -math.sin(b)))
        self.assertAlmostEqual(out.ankle, 17)
        self.assertAlmostEqual(out.shin, 24)

    def test_invalid_input(self):
        self.assertRaises(ValueError, solve_knee, (0, 900), (0, 0), 400, 365)
        self.assertRaises(ValueError, hip_height, 900, (0, 0), 400, 365, 10)
        self.assertRaises(ValueError, angles, (0, 2), (0, 1), (0, 0), (0, 0))

    def test_cycle(self):
        self.assertEqual(timing(0), timing(396))
        self.assertEqual(timing(32).cycles, 1)
        self.assertEqual(timing(177), (6, 1, 1))
        self.assertEqual(timing(197), (7, 1, 1))
        self.assertGreater(timing(143).upper, 0)
        self.assertEqual(timing(143).lower, 0)
        for i in range(396):
            p, u, l = timing(i)
            self.assertTrue(0 <= u <= 1 and 0 <= l <= 1)
            if i:
                self.assertLess(timing(i-1).cycles, p)
            if 0 < l < 1:
                self.assertTrue(.59 < p % 1 < .848)


if __name__ == '__main__':
    unittest.main()
