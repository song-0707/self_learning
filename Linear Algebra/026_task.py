# A = [[3, 1], [0, 2]]
# det(A - lambda I) = 0
# (3 - lambda)(2 - lambda) - 1(0) = 0
# (3 - lambda)(2 - lambda) = 0
# lambda_1 = 3, lambda_2 = 2
import matplotlib.pyplot as plt
import numpy as np
A = np.array([[3, 1], [0, 2]])
eigenvalues, eigenvectors = np.linalg.eig(A)
print(eigenvalues)  # [3. 2.]
print(eigenvectors)
"""
[[ 1.         -0.70710678]
 [ 0.          0.70710678]]
"""
# the eigenvalues are same as calculated
# each eigenvector is represented by a column

for i in range(2):
    v = eigenvectors[:, i]
    A_v, lambda_v = A @ v, eigenvalues[i] * v
    print(f"Pair {i + 1}")
    print(A_v)
    print(lambda_v)
    print(np.allclose(A_v, lambda_v), end='\n\n')
"""
Pair 1
[3. 0.]
[3. 0.]
True

Pair 2
[-1.41421356  1.41421356]
[-1.41421356  1.41421356]
True
"""
def cartesian_plane(graph, title, x_lim=5, y_lim=5):
    graph.set_xlim(-x_lim, x_lim)
    graph.set_ylim(-y_lim, y_lim)
    graph.set_aspect("equal")
    graph.grid(True)
    graph.axhline(0, color='black', linewidth=1.0)
    graph.axvline(0, color='black', linewidth=1.0)
    graph.set_xlabel("X")
    graph.set_ylabel("Y")
    graph.set_title(title)
    graph.legend()

v, u = [-1, 1], [1, 1]
A_v, A_u = A @ v, A @ u
fig, axes = plt.subplots(1, 2)
axes[0].quiver(0, 0, A_v[0], A_v[1],
               angles='xy',
               scale_units='xy',
               scale=1,
               color="green",
               label="A_v (after)"
               )

axes[0].quiver(0, 0, v[0], v[1],
               angles='xy',
               scale_units='xy',
               scale=1,
               color="red",
               label="v (before)"
               )
cartesian_plane(axes[0], "Eigenvector")

axes[1].quiver(0, 0, u[0], u[1],
               angles='xy',
               scale_units='xy',
               scale=1,
               color="red",
               label="u (before)"
               )
axes[1].quiver(0, 0, A_u[0], A_u[1],
               angles='xy',
               scale_units='xy',
               scale=1,
               color="green",
               label="A_u (after)"
               )
cartesian_plane(axes[1], "Normal Vector")
plt.tight_layout()
plt.show()
# left plot shows an eigenvector and the vector after transformation lies on the span of original vector
# while right plot shows a normal vector and the vector after transformation is kicked off from the span of original vector