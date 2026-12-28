"""Live 3D animation: simulate a few steps, draw, repeat."""
from collections import deque

from collections import deque

import matplotlib
matplotlib.use("TkAgg")   # open a real window; must come before pyplot

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from src.gravity.newtonian import G, accelerations


def velocity_verlet(pos, vel, mass, dt):
    a_old = accelerations(pos, mass)
    new_pos = pos + dt * vel + 0.5 * dt**2 * a_old
    new_vel = vel + 0.5 * dt * (a_old + accelerations(new_pos, mass))
    return new_pos, new_vel


def animate(pos, vel, mass, names, step, dt=0.002, steps_per_frame=5):
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")
    ax.set(xlim=(-1.7, 1.7), ylim=(-1.7, 1.7), zlim=(-1.7, 1.7),
           xlabel="x [AU]", ylabel="y [AU]", zlabel="z [AU]")

    dots = [ax.plot([], [], [], "o", label=name)[0] for name in names]
    trails = [ax.plot([], [], [], color=d.get_color(), lw=1)[0] for d in dots]
    history = deque(maxlen=60)  # recent positions, for the trails
    ax.legend()

    def update(frame):
        nonlocal pos, vel
        for _ in range(steps_per_frame):
            pos, vel = step(pos, vel, mass, dt)
        history.append(pos)
        past = np.array(history)  # (frames, N, 3)
        for i, (dot, trail) in enumerate(zip(dots, trails)):
            dot.set_data_3d(*pos[i:i + 1].T)
            trail.set_data_3d(*past[:, i].T)
        ax.set_title(f"t = {(frame + 1) * steps_per_frame * dt:.2f} years")

    animation = FuncAnimation(fig, update, interval=30, cache_frame_data=False)
    plt.show()


if __name__ == "__main__":
    names = ["Sun", "Mercury", "Venus", "Earth", "Mars"]
    mass = np.array([1.0, 1.66e-7, 2.45e-6, 3.0e-6, 3.23e-7])
    radius = np.array([0.387, 0.723, 1.0, 1.524])  # AU

    # Simplified start: circular orbits in one plane
    pos = np.zeros((5, 3))
    vel = np.zeros((5, 3))
    pos[1:, 0] = radius
    vel[1:, 1] = np.sqrt(G / radius)
    vel[0] = -mass[1:] @ vel[1:] / mass[0]  # zero total momentum

    animate(pos, vel, mass, names, velocity_verlet)