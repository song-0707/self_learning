import numpy as np
import matplotlib.pyplot as plt
import math

rng = np.random.default_rng(0)
x = rng.normal(0, 2, 200)
y = 0.8 * x + rng.normal(0, 0.6, 200)
X = np.column_stack([x, y])
X_c = X - X.mean(axis=0)
print(X_c.mean(axis=0))  # [3.33066907e-18 6.88338275e-17]

C = X_c.T @ X_c / (X_c.shape[0] - 1)
C_np = np.cov(X_c, rowvar=False)
print(C)
"""
[[3.71402942 2.89408013]
 [2.89408013 2.63388683]]
 """
print(C_np)
"""
[[3.71402942 2.89408013]
 [2.89408013 2.63388683]]
"""
print(np.allclose(C, C_np))  # True
# the sign of cov(x, y) is positive, meaning when x is increasing, y tends to increase
# cov(x, y) = 2.89408013

eigvals, eigvecs = np.linalg.eigh(C)
idx = np.argsort(eigvals)[::-1]
print(idx)  # [1 0]
eigvals_des = eigvals[idx]
print(eigvals_des)  # [6.11799902 0.22991723]
eigvecs_des = eigvecs[:, idx]
print(eigvecs_des)
"""
[[-0.7692352   0.63896573]
 [-0.63896573 -0.7692352 ]]
"""

ratio = eigvals_des / eigvals.sum()
print(ratio)  # [0.96378068 0.03621932]   [PC1, PC2]
# PC1 captures about 96.38% of the total variance

# project X_c onto PC1
PC1 = eigvecs_des[:, :1]
X_c_PC1 = X_c @ PC1
print(X_c_PC1.shape)  # (200, 1)

# project X_c onto both PC
X_c_PC = X_c @ eigvecs_des
print(X_c_PC.shape)  # (200, 2)
var = np.var(X_c_PC, axis=0, ddof=1)
print(var)  # [6.11799902 0.22991723]
print(eigvals_des)  # [6.11799902 0.22991723]
print(np.allclose(var, eigvals_des))  # True

PC2 = eigvecs_des[:, 1]
arrow1 = PC1 * math.sqrt(eigvals_des[0])
arrow2 = PC2 * math.sqrt(eigvals_des[1])
plt.scatter(X_c[:, 0], X_c[:, 1], label="data")
plt.axhline(0, color="black", linewidth=1.0)
plt.axvline(0, color="black", linewidth=1.0)

plt.quiver(0, 0, arrow1[0], arrow1[1],
           angles="xy",
           scale_units="xy",
           scale=1,
           color="red",
           label="PC1"
           )

plt.quiver(0, 0, arrow2[0], arrow2[1],
           angles="xy",
           scale_units="xy",
           scale=1,
           color="orange",
           label="PC2"
           )

plt.title("Principal Component Analysis")
plt.xlabel("X")
plt.ylabel("Y")
plt.gca().set_aspect("equal")
plt.legend()
plt.show()
# The cloud is stretched along the red PC1 arrow and very thin along the short orange PC2 arrow
# PC1 captures about 96.38% of the variance.

U, S, Vt = np.linalg.svd(X_c, full_matrices=False)
print(U.shape, S.shape, Vt.shape)  # (200, 2) (2,) (2, 2)
print(Vt)
"""
[[-0.7692352  -0.63896573]
 [-0.63896573  0.7692352 ]]
"""
print(eigvecs_des)
"""
[[-0.7692352   0.63896573]
 [-0.63896573 -0.7692352 ]]
"""
res = S ** 2 / (X_c.shape[0] - 1)
print(np.allclose(res, eigvals_des))  # True