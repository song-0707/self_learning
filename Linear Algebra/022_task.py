import numpy as np
import matplotlib.pyplot as plt

v = np.array([2, 1])
w = np.array([-1, 2])

X = [0, 0]
Y = [0, 0]
U = [v[0], w[0]]
V = [v[1], w[1]]

plt.quiver(X, Y, U, V,
           angles='xy',
           scale_units='xy',
           scale=1)
plt.xlim(-3, 3)
plt.ylim(-2, 3)
plt.gca().set_aspect("equal")
plt.grid(True)
plt.axhline(0, color='black', linewidth=1.0)
plt.axvline(0, color='black', linewidth=1.0)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Vector v and w")
plt.show()

x, y, z = v + w, 2 * v, -0.5 * w
print(x)  # [1 3]
print(y)  # [4 2]
print(z)  # [ 0.5 -1. ]

X = [0, 0, 0, 0, 0]
Y = [0, 0, 0, 0, 0]
U = [v[0], w[0], x[0], y[0], z[0]]
V = [v[1], w[1], x[1], y[1], z[1]]

plt.quiver(X, Y, U, V,
           angles='xy',
           scale_units='xy',
           scale=1,
           color=["red", "blue", "green", "orange", "black"]
           )
plt.xlim(-3, 4)
plt.ylim(-2, 4)
plt.gca().set_aspect("equal")
plt.grid(True)
plt.axhline(0, color='black', linewidth=1.0)
plt.axvline(0, color='black', linewidth=1.0)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Vectors")
plt.show()

X = [0, v[0], 0]
Y = [0, v[1], 0]
U = [v[0], w[0], x[0]]
V = [v[1], w[1], x[1]]
plt.quiver(X, Y, U, V,
           angles='xy',
           scale_units='xy',
           scale=1,
           color=["red", "blue", "green"]
           )
plt.xlim(-3, 4)
plt.ylim(-2, 4)
plt.gca().set_aspect("equal")
plt.grid(True)
plt.axhline(0, color='black', linewidth=1.0)
plt.axvline(0, color='black', linewidth=1.0)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Vectors")
plt.show()

a = np.linspace(-2, 2, 21)
b = np.linspace(-2, 2, 21)
A, B = np.meshgrid(a, b)
print(A.shape)  # (21, 21)
px, py = A * v[0] + B * w[0], A * v[1] + B * w[1]
plt.scatter(px, py)
plt.quiver([0, 0], [0, 0], [v[0], w[0]], [v[1], w[1]],
           angles='xy',
           scale_units='xy',
           scale=1,
           color=["red", "green"]
           )
plt.xlim(-7, 7)
plt.ylim(-7, 7)
plt.gca().set_aspect("equal")
plt.grid(True)
plt.axhline(0, color='black', linewidth=1.0)
plt.axvline(0, color='black', linewidth=1.0)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Vectors")
plt.show()


u1 = [1, 2]
u2 = [2, 4]
p_x, p_y = A * u1[0] + B * u2[0], A * u1[1] + B * u2[1]
plt.scatter(p_x, p_y)
plt.quiver([0, 0], [0, 0], [u1[0], u2[0]], [u1[1], u2[1]],
           angles='xy',
           scale_units='xy',
           scale=1,
           color=["red", "green"]
           )
plt.xlim(-7, 7)
plt.ylim(-7, 7)
plt.gca().set_aspect("equal")
plt.grid(True)
plt.axhline(0, color='black', linewidth=1.0)
plt.axvline(0, color='black', linewidth=1.0)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Vectors")
plt.show()