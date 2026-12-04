import numpy as np

G = 4 * np.pi**2


def grav_acc(positions, masses):
    n = positions.shape[0]
    a = np.zeros_like(positions, dtype=float)

    for i in range(n):
        r_vec = positions - positions[i]
        r = np.linalg.norm(r_vec, axis=1)
        r[i] = np.inf
        if np.any(r == 0):
            raise ValueError("Coincident point masses have undefined acceleration")
        inv_r3 = 1.0 / (r**3)
        a[i] = (G * masses[:, None] * r_vec * inv_r3[:, None]).sum(axis=0)

    return a


def system_energy_L(positions, velocities, masses):
    v2 = np.sum(velocities**2, axis=1)
    kinetic = 0.5 * np.sum(masses * v2)

    potential = 0.0
    n = positions.shape[0]
    for i in range(n - 1):
        dr = positions[i + 1 :] - positions[i]
        r = np.linalg.norm(dr, axis=1)
        potential -= G * masses[i] * np.sum(masses[i + 1 :] / r)

    angular_momentum = np.cross(positions, masses[:, None] * velocities).sum(axis=0)

    return kinetic + potential, np.linalg.norm(angular_momentum)


def advance(positions, velocities, masses, acc, dt):
    """Advance in place by one velocity-Verlet step and return new accelerations."""
    velocities += 0.5 * dt * acc
    positions += velocities * dt
    acc = grav_acc(positions, masses)
    velocities += 0.5 * dt * acc
    return acc
