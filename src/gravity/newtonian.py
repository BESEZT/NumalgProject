"""Newtonian gravity for an N-body system (3D, direct summation).

Units: astronomical units (AU), years and solar masses.
"""

import numpy as np

G = 4 * np.pi**2  # gravitational constant in AU^3 / (solar mass * year^2)


def accelerations(pos, mass):
    """Compute the gravitational acceleration of every body.

    Args:
        pos: (N, 3) array of positions [AU].
        mass: (N,) array of masses [solar masses].

    Returns:
        (N, 3) array of accelerations [AU / year^2].
    """
    n_bodies = len(mass)
    acc = np.zeros((n_bodies, 3))

    for i in range(n_bodies):  # body being pulled
        for j in range(n_bodies):  # body doing the pulling
            if i == j:  # a body does not pull itself
                continue

            r = pos[j] - pos[i]  # vector from body i to body j
            distance = np.sqrt(r[0]**2 + r[1]**2 + r[2]**2)

            # Newton's law: the vector r / distance^3 has magnitude
            # 1 / distance^2 and points towards body j
            acc[i] += G * mass[j] * r / distance**3

    return acc


if __name__ == "__main__":
    # Sanity check: Earth at 1 AU should feel about 4*pi^2 towards the Sun
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    masses = np.array([1.0, 3e-6])
    print(accelerations(positions, masses))