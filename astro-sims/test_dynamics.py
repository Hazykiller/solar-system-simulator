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

    def test_reset_refuses_occupied_destination_without_changing_state(self):
        import orbit_sim as sim
        was_paused = sim.paused
        try:
            sim.reset_solar_system(None)
            sim.paused = True
            sim.selected = 1
            sim.positions[1] = [0.0, 0.5, 0.0]
            sim.positions[2] = sim.initial_positions[1]
            sim.acc = grav_acc(sim.positions, sim.masses)
            before = sim.positions.copy()
            sim.reset_body(None)
            np.testing.assert_array_equal(sim.positions, before)
            sim.animate(0)
            self.assertIn("Cannot reset", sim.info_text.get_text())

            sim.positions[2] = sim.initial_positions[2]
            sim.reset_body(None)
            np.testing.assert_array_equal(sim.positions[1], sim.initial_positions[1])
            self.assertNotIn("Cannot reset", sim.info_text.get_text())
        finally:
            sim.reset_solar_system(None)
            sim.paused = was_paused
