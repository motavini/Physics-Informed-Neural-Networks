"""
Non-linear Stationary Heat Equation using PINNs
"""

import deepxde as dde
import numpy as np
import tensorflow as tf
import math
from matplotlib import pyplot as plt
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

# -------------------------------
# Define the source term g(a)
# -------------------------------
def g(a):
    return a**2 - 6*a + 15

# -------------------------------
# Analytical solution for comparison
# -------------------------------
def solution(x):
    x0, a = x[:, 0:1], x[:, 1:2]
    g0 = g(a)
    return g0 * np.sin(np.pi * x0)

# -------------------------------
# PDE definition
# -------------------------------
def pde(x, y):
    x0 = x[:, 0:1]
    a = x[:, 1:2]
    dy_x = dde.grad.jacobian(y, x, i=0, j=0)
    dy_xx = dde.grad.hessian(y, x, i=0, j=0)
    k = 1 + a * (x0 - x0**2)
    dk_x = a * (1 - 2 * x0)
    g0 = g(a)
    f = -(dk_x * g0 * math.pi * tf.cos(np.pi * x0)) + (k * (g0 * (math.pi**2) * tf.sin(np.pi * x0)))
    return -(dk_x * dy_x) - (k * dy_xx) - f

# -------------------------------
# Geometry and boundary conditions
# -------------------------------
geom = dde.geometry.Rectangle(xmin=[0, 1], xmax=[1, 5])

def boundary_l(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0], 0)

def boundary_r(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0], 1)

# -------------------------------
# Data for PINN
# -------------------------------
data = dde.data.PDE(
    geom,
    pde,
    [],
    num_domain=3000,
    solution=solution,
    num_test=3000,
)

# -------------------------------
# Neural network
# -------------------------------
layer_size = [2] + [60] * 4 + [1]
activation = "tanh"
initializer = "Glorot uniform"
net = dde.nn.FNN(layer_size, activation, initializer)

# Output transform to satisfy boundary conditions
def output_transform(x, y):
    x0 = x[:, 0:1]
    return x0 * (1 - x0) * y

net.apply_output_transform(output_transform)

# -------------------------------
# Model training
# -------------------------------
model = dde.Model(data, net)
model.compile("adam", lr=0.001, metrics=["l2 relative error"])
losshistory, train_state = model.train(iterations=15000)

model.compile("L-BFGS", metrics=["l2 relative error"])
losshistory, train_state = model.train()

dde.saveplot(losshistory, train_state, issave=True, isplot=True)

# -------------------------------
# Predictions and plotting
# -------------------------------
a_val = 5
x = np.linspace(0, 1, 100).ravel()
a0 = np.repeat(a_val, len(x)).ravel()
input_data = np.vstack((x, a0)).T

predicted = model.predict(input_data)
analytical = solution(input_data)

plt.figure(figsize=(10, 5))
plt.plot(x, analytical, color="green", label="Analytical Solution")
plt.plot(x, predicted, color="red", linestyle="dashed", label="PINN Prediction")
plt.xlabel("x (m)")
plt.ylabel("Temperature T (K)")
plt.legend()
plt.title("Non-linear Stationary Heat Equation")
plt.show()

# -------------------------------
# Integrate model predictions
# -------------------------------
def integ(a):
    def pred(x):
        return model.predict([[x, a]])
    I, _ = quad(pred, 0, 1)
    return I

a_values = np.linspace(1, 5, 100)
p = np.array([integ(a_i) for a_i in a_values])
s = g(a_values) * 2 / np.pi

plt.figure(figsize=(10, 5))
plt.plot(a_values, p, label="Integrated PINN")
plt.plot(a_values, s, linestyle="dashed", label="Analytical")
plt.xlabel("α")
plt.ylabel("θ (radians)")
plt.legend()
plt.title("Integral Comparison")
plt.show()

# -------------------------------
# Minimize integral function
# -------------------------------
res = minimize_scalar(integ, bounds=[1, 5])
print("Minimum of integral function occurs at α =", res.x)
