import unittest
import numpy as np
from benchmark import circular_orbit
from dynamics import grav_acc


class DynamicsTests(unittest.TestCase):
    def test_second_order_orbit_convergence(self):
        coarse, _ = circular_orbit(64)
        fine, drift = circular_orbit(128)
        self.assertTrue(3.8 < coarse / fine < 4.2)
        self.assertLess(drift, 2e-6)

    def test_coincident_points(self):
        with self.assertRaises(ValueError):
            grav_acc(np.zeros((2, 3)), np.ones(2))

    def test_reset_after_selecting_rogue(self):
        import orbit_sim as sim
        sim.on_add_foreign(None)
        self.assertEqual(len(sim.labels), len(sim.names))
        self.assertEqual(sim.labels[-1].get_text(), "Rogue")
        sim.selected = len(sim.names) - 1
        sim.reset_solar_system(None)
        sim.animate(0)
        self.assertEqual(len(sim.names), 9)
