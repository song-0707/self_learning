import numpy as np
import matplotlib.pyplot as plt
from matplotlib_inline import backend_inline

backend_inline.set_matplotlib_formats('retina')

a = np.arange(-3, 4)
b = np.arange(-3, 4)
X, Y = np.meshgrid(a, b)
dots = np.vstack([X.flatten(), Y.flatten()])
print(dots.shape)  # (2, 49)

r = np.radians(45)
R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
print(R)
"""
[[ 0.70710678 -0.70710678]
 [ 0.70710678  0.70710678]]
"""

S = np.array([[2, 0], [0, 0.5]])
H = np.array([[1, 1], [0, 1]])

dots_R = R @ dots
dots_S = S @ dots
dots_H = H @ dots
print(dots_R.shape,
      dots_S.shape,
      dots_H.shape)  # (2, 49) (2, 49) (2, 49)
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
    graph.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize="small")
fig, axes = plt.subplots(1, 3)
axes[0].scatter(dots[0], dots[1], color="grey", label="original")
axes[0].scatter(dots_R[0], dots_R[1], color="green", label="rotated")
cartesian_plane(axes[0], "Rotation")

axes[1].scatter(dots[0], dots[1], color="grey", label="original")
axes[1].scatter(dots_S[0], dots_S[1], color="blue", label='scaled')
cartesian_plane(axes[1], "Scaling", 7, 7)

axes[2].scatter(dots[0], dots[1], color="grey", label="original")
axes[2].scatter(dots_H[0], dots_H[1], color="red", label='sheared')
cartesian_plane(axes[2], "Shear", 7, 7)
plt.tight_layout()
plt.show()

HR = H @ R
RH = R @ H

print(HR)
print(RH)
"""
[[1.41421356 0.        ]
 [0.70710678 0.70710678]]
[[0.70710678 0.        ]
 [0.70710678 1.41421356]]
"""
dots_HR = HR @ dots
dots_RH = RH @ dots
fig, axes = plt.subplots(1, 2)
axes[0].scatter(dots[0], dots[1], color="grey", label="original")
axes[0].scatter(dots_HR[0], dots_HR[1], color="green", label="Rotate then Shear")
cartesian_plane(axes[0], "Rotate then Shear", 7, 7)
axes[1].scatter(dots[0], dots[1], color="grey", label="original")
axes[1].scatter(dots_RH[0], dots_RH[1], color="blue", label="Shear then Rotate")
cartesian_plane(axes[1], "Shear then Rotate", 7, 7)
plt.tight_layout()
plt.show()