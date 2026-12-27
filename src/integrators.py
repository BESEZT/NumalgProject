"""Euler time steppers for the N-body problem (3D).

Each function advances the system by dt and returns (new_pos, new_vel).
pos, vel: (N, 3) arrays. mass: (N,) array.
The gravity solver can be chosen with the `accelerations` argument.
"""

import numpy as np

from src.gravity.newtonian import accelerations as newton_acc, G
from src.gravity.barnes_hut import accelerations as barnes_acc


def explicit_euler(pos, vel, mass, dt, accelerations=newton_acc):
    """Use only the values at the start of the step."""
    new_pos = pos + dt * vel
    new_vel = vel + dt * accelerations(pos, mass)
    return new_pos, new_vel


def implicit_euler(pos, vel, mass, dt, accelerations=newton_acc,
                   tol=1e-12, max_iter=50):
    """Use the values at the END of the step, found by fixed-point iteration.

    r1 = r + dt*v1 and v1 = v + dt*a(r1)  =>  r1 = r + dt*v + dt^2*a(r1)
    """
    new_pos = pos + dt * vel  # initial guess
    for _ in range(max_iter):
        previous = new_pos
        new_pos = pos + dt * vel + dt**2 * accelerations(previous, mass)
        if np.max(np.abs(new_pos - previous)) < tol:
            return new_pos, (new_pos - pos) / dt
    raise RuntimeError("Fixed-point iteration did not converge; reduce dt")


def acceleration_jacobian(pos, mass):
    """Derivative of all accelerations with respect to all positions (3N, 3N)."""
    n_bodies = len(mass)
    jac = np.zeros((3 * n_bodies, 3 * n_bodies))

    for i in range(n_bodies):
        rows = slice(3 * i, 3 * i + 3)
        for j in range(n_bodies):
            if i == j:
                continue
            r = pos[j] - pos[i]
            d = np.linalg.norm(r)
            block = G * mass[j] * (np.eye(3) / d**3
                                   - 3 * np.outer(r, r) / d**5)
            jac[rows, 3 * j:3 * j + 3] = block  # da_i / dr_j
            jac[rows, rows] -= block            # da_i / dr_i
    return jac


def implicit_euler_newton(pos, vel, mass, dt, accelerations=newton_acc,
                          tol=1e-12, max_iter=20):
    """Implicit Euler, with the same equation solved by Newton's method.

    Find x with F(x) = x - r - dt*v - dt^2*a(x) = 0.
    """
    new_pos = pos + dt * vel  # initial guess
    identity = np.eye(pos.size)
    for _ in range(max_iter):
        residual = (new_pos - pos - dt * vel
                    - dt**2 * accelerations(new_pos, mass))
        jac = identity - dt**2 * acceleration_jacobian(new_pos, mass)
        delta = np.linalg.solve(jac, -residual.ravel()).reshape(pos.shape)
        new_pos = new_pos + delta
        if np.max(np.abs(delta)) < tol:
            return new_pos, (new_pos - pos) / dt
    raise RuntimeError("Newton's method did not converge; reduce dt")


if __name__ == "__main__":  # one step for Sun and Earth
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    velocities = np.array([[0.0, 0.0, 0.0], [0.0, 2 * np.pi, 0.0]])
    masses = np.array([1.0, 3e-6])
    for step in (explicit_euler, implicit_euler, implicit_euler_newton):
        p, v = step(positions, velocities, masses, 0.001)
        print(step.__name__, p[1], v[1])