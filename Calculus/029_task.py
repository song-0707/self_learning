import matplotlib.pyplot as plt
import numpy as np

def forward_difference(x, h, dy_dx):
    f_x = x ** 3
    f_xh = (x + h) ** 3
    appro = (f_xh - f_x) / h

    return appro, abs(appro - dy_dx)


h_list = [0.1, 0.01, 0.001]

for h in h_list:
    approximation, abs_err = forward_difference(2, h, 12)
    print(f"h: {h}")
    print(f"approximation: {approximation}")
    print(f"absolute error: {abs_err}", end="\n\n")

"""
h: 0.1
approximation: 12.61000000000001
absolute error: 0.6100000000000101

h: 0.01
approximation: 12.060099999999707
absolute error: 0.060099999999707165

h: 0.001
approximation: 12.006000999997823
absolute error: 0.006000999997823442
"""
# when h gets 10x smaller, the absolute error will become 10x smaller

def central_difference(x, h, dy_dx):
    appro = (((x + h) ** 3) - ((x - h) ** 3)) / (2 * h)
    return appro, abs(appro - dy_dx)

for h in h_list:
    forward_app, forward_err = forward_difference(2, h, 12)
    central_app, central_err = central_difference(2, h, 12)
    print(f"h: {h}")
    print(f"forward approximation: {forward_app}")
    print(f"central approximation: {central_app}")
    print(f"forward error: {forward_err}")
    print(f"central error: {central_err}", end="\n\n")

"""
h: 0.1
forward approximation: 12.61000000000001
central approximation: 12.010000000000009
forward error: 0.6100000000000101
central error: 0.010000000000008669

h: 0.01
forward approximation: 12.060099999999707
central approximation: 12.000099999999847
forward error: 0.060099999999707165
central error: 9.999999984700025e-05

h: 0.001
forward approximation: 12.006000999997823
central approximation: 12.000000999998317
forward error: 0.006000999997823442
central error: 9.999983170416726e-07
"""

h_list = np.logspace(-1, -5, 20)
_, forward_err_list = forward_difference(2, h_list, 12)
__, central_err_list = central_difference(2, h_list, 12)

plt.loglog(h_list, forward_err_list, label="Forward Error")
plt.loglog(h_list, central_err_list, label="Central Error")
plt.xlabel("h")
plt.ylabel("absolute error")
plt.title("Forward Error vs Central Error")
plt.legend()
plt.show()
# when h gets 10x smaller, the central error gets 100x smaller

def numerical_derivative(f, x, h=1e-5):
    appro = (f(x + h) - f(x - h)) / (2 * h)
    return appro

x = np.linspace(0, 2 * np.pi, 100)
sin_dev = numerical_derivative(np.sin, x)
err = sin_dev - np.cos(x)
print(abs(err).max())  # 5.452438500697099e-11

plt.plot(x, np.cos(x), label="exact derivative", color="red")
plt.plot(x, sin_dev, label="numerical derivative", linestyle="--", color="green")
plt.plot(x, np.sin(x), label="original function", color="blue")
plt.xlabel("X")
plt.ylabel("value")
plt.title("Sin and Its Derivative")
plt.legend()
plt.show()

x = np.linspace(0, 2, 100)
exp_dev = numerical_derivative(np.exp, x)
print(abs(exp_dev - np.exp(x)).max())  # 1.8567991588724908e-10

plt.plot(x, np.exp(x), label="exact derivative", color="red")
plt.plot(x, exp_dev, label="numerical derivative", linestyle="--", color="green")
plt.plot(x, np.exp(x), label="original function", color="blue")
plt.xlabel("X")
plt.ylabel("value")
plt.title("Exponential and Its Derivative")
plt.legend()
plt.show()


# central difference is more accurate. At h = 0.1, 0.61 / 0.01 ≈ 61× more accurate
# from the exp plot, the derivative of exponential equals to the original function