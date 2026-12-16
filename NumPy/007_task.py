import numpy as np
import matplotlib.pyplot as plt
import time

path = r"C:\Users\USER 01\OneDrive\桌面\图片\屏幕快照\Screenshot 2024-11-22 163221.png"
img = plt.imread(path)
img = img[..., :3]
print(img.shape, img.dtype)  # (867, 1322, 3) float32

# 1
R, G, B = img[..., 0], img[..., 1], img[..., 2]
gray = 0.299 * R + 0.587 * G + 0.114 * B

print(gray.shape, gray.dtype, gray.min(), gray.max())  # (867, 1322) float32 0.16422746 0.9982118
plt.imshow(gray, cmap="gray")
plt.axis("off")
# plt.show()

r, g, b = img[0, 0]
manual = 0.299 * r + 0.587 * g + 0.114 * b
print(manual, gray[0, 0], np.isclose(manual, gray[0, 0]))  # 0.2861333416253328 0.28613335 True

# 2
gray_flip_horizontal = gray[:, ::-1]
print(gray_flip_horizontal.shape)  # (867, 1322)
plt.imshow(gray_flip_horizontal, cmap="gray")
plt.axis("off")
# plt.show()
print(np.array_equal(gray, gray_flip_horizontal[:, ::-1]))  # True

gray_flip_vertical = gray[::-1, :]
print(gray_flip_vertical.shape)  # (867, 1322)
plt.imshow(gray_flip_vertical, cmap="gray")
plt.axis("off")
# plt.show()
print(np.array_equal(gray, gray_flip_vertical[::-1, :]))  # True

H, W = gray.shape
height_one_per_four = H // 4
height_three_per_four = H // 4 * 3
width_one_per_four = W // 4
width_three_per_four = W // 4 * 3

gray_middle = gray[height_one_per_four: height_three_per_four, width_one_per_four: width_three_per_four]
print(gray_middle.shape)  # (432, 660)
plt.imshow(gray_middle, cmap="gray")
plt.axis("off")
# plt.show()


# 3

t0 = time.perf_counter()
A = np.zeros((H - 2, W - 2))
for i in range(1, H - 1):
    for j in range(1, W - 1):
        A[i - 1, j - 1] = gray[i - 1: i + 2, j - 1: j + 2].mean()

t1 = time.perf_counter()
B = np.zeros((H - 2, W - 2))
for di in range(3):
    for dj in range(3):
        B += gray[di: di + (H - 2), dj: dj + (W - 2)]
B = B / 9

t2 = time.perf_counter()
print("A:", t1 - t0, "s")  # A: 4.189625300001353 s
print("B:", t2 - t1, "s")  # B: 0.009226899943314493 s
print("B faster than A by", (t1 - t0) / (t2 - t1), "times")  # B faster than A by 454.06640645724326 times
print(A.shape, B.shape, np.allclose(A, B))  # (865, 1320) (865, 1320) True

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(gray, cmap="gray")
axes[0].set_title("original")
axes[0].axis("off")

axes[1].imshow(B, cmap="gray")
axes[1].set_title("blurred")
axes[1].axis("off")

# plt.show()

print(gray.min(), gray.max())
print(B.min(), B.max())
print(gray[10, 10], B[10, 10])
print(np.allclose(A, B))

# 4
'''
a = np.arange(9).reshape(3, 3)
print(np.pad(a, 1, mode="constant"))
"""
[[0 0 0 0 0]
 [0 0 1 2 0]
 [0 3 4 5 0]
 [0 6 7 8 0]
 [0 0 0 0 0]]
"""
print(np.pad(a, 1, mode="edge"))
"""
[[0 0 1 2 2]
 [0 0 1 2 2]
 [3 3 4 5 5]
 [6 6 7 8 8]
 [6 6 7 8 8]]
"""
print(np.pad(a, 1, mode="reflect"))
"""
[[4 3 4 5 4]
 [1 0 1 2 1]
 [4 3 4 5 4]
 [7 6 7 8 7]
 [4 3 4 5 4]]
"""
print(np.pad(np.array([0, 1, 5]), 1, mode="reflect"))
'''


def blur(img):
    H, W = img.shape
    out = np.zeros((H - 2, W - 2))
    for di in range(3):
        for dj in range(3):
            out += img[di: di + H - 2, dj: dj + W - 2]
    return out / 9


r_const = blur(np.pad(gray, 1, mode="constant"))
r_edge = blur(np.pad(gray, 1, mode="edge"))
r_reflect = blur(np.pad(gray, 1, mode="reflect"))

print(r_const.shape, r_edge.shape, r_reflect.shape)  # (867, 1322) (867, 1322) (867, 1322)
for name, r in [("gray", gray), ("const", r_const), ("edge", r_edge), ("reflect", r_reflect)]:
    print(name, r[0, 0], r[0, 5], r[-1, -1])

# gray 0.28613335 0.28613335 0.28613335
# const 0.127170377307468 0.190755565961202 0.127170377307468
# edge 0.286133348941803 0.286133348941803 0.286133348941803
# reflect 0.286133348941803 0.286133348941803 0.286133348941803
