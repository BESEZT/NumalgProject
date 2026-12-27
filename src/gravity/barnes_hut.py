"""Barnes-Hut gravity in 3D (octree).

A distant group of bodies is replaced by one point mass at its centre of mass.
Units: astronomical units (AU), years and solar masses.
"""

import numpy as np

G = 4 * np.pi**2  # AU^3 / (solar mass * year^2)
MAX_DEPTH = 50    # stops endless splitting if two bodies (nearly) coincide


class Node:
    """A cube of space holding some of the bodies."""

    def __init__(self, center, half_size, indices, pos, mass, depth=0):
        self.center = center
        self.half_size = half_size
        self.indices = indices  # which bodies are inside this cube
        self.mass = mass[indices].sum()
        self.com = mass[indices] @ pos[indices] / self.mass  # centre of mass
        self.children = []

        if len(indices) == 1 or depth == MAX_DEPTH:
            return  # leaf: do not split further

        # Label each body with its octant: one True/False per axis
        above = pos[indices] > center
        for octant in np.unique(above, axis=0):  # only non-empty octants
            inside = indices[np.all(above == octant, axis=1)]
            shift = np.where(octant, 0.5, -0.5) * half_size
            self.children.append(Node(center + shift, half_size / 2,
                                      inside, pos, mass, depth + 1))


def point_pull(r, m):
    """Acceleration caused by a point mass m at relative position r."""
    return G * m * r / np.linalg.norm(r)**3


def node_pull(node, i, pos, mass, theta):
    """Acceleration of body i caused by all bodies in this node."""
    if not node.children:  # leaf: add its bodies one by one
        acc = np.zeros(3)
        for j in node.indices:
            if j != i:
                acc += point_pull(pos[j] - pos[i], mass[j])
        return acc

    r = node.com - pos[i]
    contains_i = np.all(np.abs(pos[i] - node.center) <= node.half_size)

    # Opening criterion: cube width / distance < theta means "far enough"
    if not contains_i and 2 * node.half_size < theta * np.linalg.norm(r):
        return point_pull(r, node.mass)

    # Too close: look inside the cube
    return sum(node_pull(child, i, pos, mass, theta)
               for child in node.children)


def accelerations(pos, mass, theta=0.5):
    """(N, 3) positions and (N,) masses -> (N, 3) accelerations.

    Smaller theta is more accurate and slower; theta = 0 is the direct sum.
    All masses must be positive.
    """
    low, high = pos.min(axis=0), pos.max(axis=0)
    root = Node((low + high) / 2, (high - low).max() / 2,
                np.arange(len(mass)), pos, mass)
    return np.array([node_pull(root, i, pos, mass, theta)
                     for i in range(len(mass))])

#Quick sanity check with earth and sun excpected value ~1.18 ; -3.95
'''
    if __name__ == "__main__":
    # Sanity check: Earth at 1 AU should feel about 4*pi^2 towards the Sun
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    masses = np.array([1.0, 3e-6])
    print(accelerations(positions, masses))
'''
