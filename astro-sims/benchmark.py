"""One-period convergence for a circular orbit with unit relative separation."""
import numpy as np
from dynamics import G, advance, grav_acc, system_energy_L


def circular_orbit(steps):
    masses = np.array([0.75, 0.25])
    positions = np.array([[-0.25, 0., 0.], [0.75, 0., 0.]])
    velocities = np.zeros_like(positions)
    velocities[:, 1] = positions[:, 0] * np.sqrt(G)
    initial = positions.copy()
    energy, _ = system_energy_L(positions, velocities, masses)
    acc = grav_acc(positions, masses)
    max_drift = 0.
    for _ in range(steps):
        acc = advance(positions, velocities, masses, acc, 1 / steps)
        current, _ = system_energy_L(positions, velocities, masses)
        max_drift = max(max_drift, abs(current / energy - 1))
    relative_error = np.linalg.norm(np.diff(positions - initial, axis=0))
    return relative_error, max_drift


if __name__ == "__main__":
    print("steps,relative_position_error_au,max_fractional_energy_error")
    for resolution in (64, 128, 256, 512):
        print(resolution, *circular_orbit(resolution), sep=",")
