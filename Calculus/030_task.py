# f(x) = (3x + 1) ^ 5
# f'(x) = 5 (3x + 1) ^ 4 * 3
# f'(x) = 15(3x + 1) ^ 4

# f(x) = sin(x^2)
# f'(x) = cos(x^2) * 2x

# f(x) = e^2x
# f'(x) = e^2x * 2
# f'(x) = 2e^2x

# f(x) = x^2 * sin(x)
# f'(x) = x^2 * cos(x) + sin(x) * 2x

# f(x) = ln(x^2 + 1)
# f'(x) = (1 / (x^2 + 1)) * 2x
# f'(x) = 2x / (x^2 + 1)

# f(x) = sqrt(1 + x^3)
# f'(x) = (1 / (2 sqrt(1 + x^3))) * 3x^2
# f'(x) = 3x^2 / (2 sqrt(1 + x^3))

# f(x) = x * e^(-x)
# f'(x) = x * -e^(-x) + e^(-x) * 1
# f'(x) = -xe^(-x) + e^(-x)
# f'(x) = e^(-x)(-x + 1)

# f(x) = 1 / (1 + e^(-x))
# f(x) = (1 + e^(-x)) ^ -1
# f'(x) = -1 (1 + e^(-x)) ^ -2 * -e^(-x)
# f'(x) = e^(-x) / (1 + e^(-x)) ^ 2
# f'(x) = (1 / (1 + e^(-x))) * (e^(-x) / (1 + e^(-x)))
# f'(x) = (1 / (1 + e^(-x))) * ((1 + e^(-x) - 1) / (1 + e^(-x)))
# f'(x) = (1 / (1 + e^(-x))) * (((1 + e^(-x)) / (1 + e^(-x))) - (1 / (1 + e^(-x))))
# f'(x) = (1 / (1 + e^(-x))) * (1 - (1 / (1 + e^(-x))))
# f'(x) = f(x) * (1 - f(x))

import numpy as np
import matplotlib.pyplot as plt

def numerical_derivative(f, x, h=1e-5):
    approx = (f(x + h) - f(x - h)) / (2 * h)
    return approx

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

pairs = [
    ("(3x + 1) ^ 5", lambda x: ((3 * x) + 1) ** 5, lambda x: 15 * ((3 * x) + 1) ** 4),
    ("sin(x ^ 2)", lambda x: np.sin(x ** 2), lambda x: np.cos(x ** 2) * 2 * x),
    ("e ^ 2x", lambda x: np.exp(2 * x), lambda x: 2 * np.exp(2 * x)),
    ("x ^ 2 * sin(x)", lambda x: x ** 2 * np.sin(x), lambda x: x ** 2 * np.cos(x) + np.sin(x) * 2 * x),
    ("ln(x ^ 2 + 1)", lambda x: np.log(x ** 2 + 1), lambda x: (2 * x) / (x ** 2 + 1)),
    ("sqrt(1 + x ^ 3)", lambda x: np.sqrt(1 + x ** 3), lambda x: 3 * x ** 2 / (2 * np.sqrt(1 + x ** 3))),
    ("x * e ^ (-x)", lambda x: x * np.exp(-x), lambda x: np.exp(-x) * (-x + 1)),
    ("1 / (1 + e ^ (-x))", lambda x: sigmoid(x), lambda x: sigmoid(x) * (1 - sigmoid(x)))
]

x = 0.5
for name, f, df in pairs:
    exact = df(x)
    approx = numerical_derivative(f, x)
    print(f"f(x) = {name}")
    print(f"At x = {x},")
    print(f"f'(x) = {exact}")
    print(f"approximation: {approx}")
    print(f"error: {abs(exact - approx)}", end="\n\n")

"""
f(x) = (3x + 1) ^ 5
At x = 0.5,
f'(x) = 585.9375
approximation: 585.9375001641354
error: 1.6413537196058314e-07

f(x) = sin(x ^ 2)
At x = 0.5,
f'(x) = 0.9689124217106447
approximation: 0.9689124216685773
error: 4.2067460626071806e-11

f(x) = e ^ 2x
At x = 0.5,
f'(x) = 5.43656365691809
approximation: 5.436563657279513
error: 3.6142289161489316e-10

f(x) = x ^ 2 * sin(x)
At x = 0.5,
f'(x) = 0.6988211790767962
approximation: 0.6988211791354725
error: 5.867628605216169e-11

f(x) = ln(x ^ 2 + 1)
At x = 0.5,
f'(x) = 0.8
approximation: 0.7999999999591666
error: 4.0833447734200945e-11

f(x) = sqrt(1 + x ^ 3)
At x = 0.5,
f'(x) = 0.3535533905932738
approximation: 0.3535533906195986
error: 2.6324831203794474e-11

f(x) = x * e ^ (-x)
At x = 0.5,
f'(x) = 0.3032653298563167
approximation: 0.30326532988178556
error: 2.546884925180848e-11

f(x) = 1 / (1 + e ^ (-x))
At x = 0.5,
f'(x) = 0.2350037122015945
approximation: 0.23500371220119828
error: 3.9621084191310274e-13
"""

# f(x, y) = x^2 + 3y^2
# del_f/del_x = 2x
# del_f/del_y = 6y

def f(x, y):
    return (x ** 2) + (3 * y ** 2)

def partial_x(f, x, y, h=1e-5):
    approx = (f(x + h, y) - f(x - h, y)) / (2 * h)
    return approx

def partial_y(f, x, y, h=1e-5):
    approx = (f(x, y + h) - f(x, y - h)) / (2 * h)
    return approx

x, y = 1, 2
dfdx = lambda x, y: 2 * x
dfdy = lambda x, y: 6 * y
exact = dfdx(x, y)
approx = partial_x(f, x, y)
print(f"df/dx: {exact}, approx: {approx}, error: {abs(exact - approx)}")

exact = dfdy(x, y)
approx = partial_y(f, x, y)
print(f"df/dy: {exact}, approx: {approx}, error: {abs(exact - approx)}")


x, y = np.linspace(-3, 3, 100), np.linspace(-3, 3, 100)
X, Y = np.meshgrid(x, y)
print(X.shape, Y.shape)  # (100, 100) (100, 100)
Z = f(X, Y)
plt.contour(X, Y, Z, levels=15)

Xq, Yq = np.linspace(-3, 3, 11), np.linspace(-3, 3, 11)
Xq, Yq = np.meshgrid(Xq, Yq)
U, V = dfdx(Xq, Yq), dfdy(Xq, Yq)
plt.quiver(Xq, Yq, U, V)
plt.axis("equal")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Contours of f(x, y) = x² + 3y² with gradient arrows")
plt.show()

# every arrow is perpendicular to the contour line, and the gradient points to the direction where the height changes fastest.
# This is uphill as the center is the lowest point. The arrows point away from the center.
# The arrow at (0, 2) is longer because the contour lines there are closer together, which means the ground is steeper.