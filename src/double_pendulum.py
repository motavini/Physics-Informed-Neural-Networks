"""Double Pendulum model with Fourier Features
"""

# ----------------------------
# Imports
# ----------------------------

import deepxde as dde
import numpy as np
import math
import tensorflow as tf
from matplotlib import pyplot as plt
from scipy.integrate import solve_ivp

# ----------------------------
# Physical Parameters
# ----------------------------
m1 = 1
m2 = 1
L1 = 1
L2 = 1
g = 9.81

# Initial Conditions
theta1 = np.pi / 180
theta1d = 0.0
theta2 = np.pi / 360
theta2d = 0.0

# ----------------------------
# Define ODE System
# ----------------------------
def ode_system(x, y):
    y1, y2, y3, y4 = y[:, 0:1], y[:, 1:2], y[:, 2:3], y[:, 3:]
    dy1_x = dde.grad.jacobian(y, x, i=0)
    dy2_x = dde.grad.jacobian(y, x, i=1)
    dy3_x = dde.grad.jacobian(y, x, i=2)
    dy4_x = dde.grad.jacobian(y, x, i=3)

    eq1 = (-g*(2*m1+m2)*tf.sin(y1) - m2*g*tf.sin(y1-2*y2)
           - 2*tf.sin(y1-y2)*m2*(L2*y4**2 + L1*tf.cos(y1-y2)*y3**2)) / \
          (L1*(2*m1+m2 - m2*tf.cos(2*y1-2*y2)))

    eq2 = (2*tf.sin(y1-y2)*(L1*(m1+m2)*y3**2 + g*(m1+m2)*tf.cos(y1)
           + L2*m2*tf.cos(y1-y2)*y4**2)) / (L2*(2*m1+m2 - m2*tf.cos(2*y1-2*y2)))

    return [dy1_x - y3, dy2_x - y4, dy3_x - eq1, dy4_x - eq2]

# ----------------------------
# Initial Conditions
# ----------------------------
def boundary(_, on_initial):
    return on_initial

geom = dde.geometry.TimeDomain(0, 8)

ic1 = dde.icbc.IC(geom, lambda x: theta1, boundary, component=0)
ic2 = dde.icbc.IC(geom, lambda x: theta2, boundary, component=1)
ic3 = dde.icbc.IC(geom, lambda x: theta1d, boundary, component=2)
ic4 = dde.icbc.IC(geom, lambda x: theta2d, boundary, component=3)

data = dde.data.PDE(geom, ode_system, [ic1, ic2, ic3, ic4], num_domain=1500, num_boundary=2)

# ----------------------------
# Neural Network (with Fourier features)
# ----------------------------
layer_size = [1] + [100]*4 + [4]
activation = "tanh"
initializer = "Glorot uniform"
net = dde.nn.FNN(layer_size, activation, initializer)

# Fourier features for input
def input_transform(t):
    return tf.concat(
        tuple([t] + [tf.sin(i*t) for i in range(1, 26)] + [tf.sin(34*t)]),
        axis=1
    )

net.apply_feature_transform(input_transform)

# ----------------------------
# Model Training
# ----------------------------
model = dde.Model(data, net)
model.compile("adam", lr=0.001)
losshistory, train_state = model.train(iterations=100)

model.compile("L-BFGS")
model.train_step.optimizer_kwargs = {"options": {"maxiter": 100}}

# Model checkpoint
checker = dde.callbacks.ModelCheckpoint("model/model.ckpt", save_better_only=True, period=50)
model.train(epochs=100, callbacks=[checker])

# Plot training loss
dde.saveplot(losshistory, train_state, issave=True, isplot=True)

# Restore and continue training
model.restore("model.ckpt-528.ckpt", verbose=1)
losshistory, train_state = model.train(iterations=100, model_restore_path="model.ckpt-528.ckpt")

# ----------------------------
# Prediction and Plotting
# ----------------------------
t = np.linspace(0, 10, 100).reshape(100, 1)
s_pred = model.predict(t)
theta1_pred = s_pred[:, 0:1]
theta2_pred = s_pred[:, 1:2]

plt.figure()
plt.plot(t, theta1_pred, color="red", linestyle="dashed", label="Theta1_pred")
plt.plot(t, theta2_pred, color="orange", linestyle="dashed", label="Theta2_pred")
plt.legend()
plt.xlabel("Time [s]")
plt.ylabel("Theta [rad]")
plt.title("Predicted Pendulum Angles")
plt.show()

# ----------------------------
# Reference Solution using solve_ivp
# ----------------------------
params = [m1, m2, L1, L2, g]

def func(t, y, m1, m2, L1, L2, g):
    dy1_x = y[2]
    dy2_x = y[3]
    dy3_x = (-g*(2*m1+m2)*math.sin(y[0]) - m2*g*math.sin(y[0]-2*y[1])
             - 2*math.sin(y[0]-y[1])*m2*(L2*y[3]**2 + L1*math.cos(y[0]-y[1])*y[2]**2)) / \
            (L1*(2*m1+m2 - m2*math.cos(2*y[0]-2*y[1])))
    dy4_x = (2*math.sin(y[0]-y[1])*(L1*(m1+m2)*y[2]**2 + g*(m1+m2)*math.cos(y[0])
             + L2*m2*math.cos(y[0]-y[1])*y[3]**2)) / (L2*(2*m1+m2 - m2*math.cos(2*y[0]-2*y[1])))
    return np.array([dy1_x, dy2_x, dy3_x, dy4_x])

ti, tf = 0.0, 60.0
t_eval = np.linspace(ti, tf, 1000)
sol = solve_ivp(func, [ti, tf], [theta1, theta2, theta1d, theta2d], t_eval=t_eval, args=params)

plt.figure()
plt.plot(sol.t, sol.y[0], sol.t, sol.y[1], label="Reference")
plt.xlim([6, 12])
plt.ylim([-0.05, 0.05])
plt.plot(t, theta1_pred, color="red", linestyle="dashed", label="Theta1_pred")
plt.plot(t, theta2_pred, color="green", linestyle="dashed", label="Theta2_pred")
plt.legend()
plt.xlabel("Time [s]")
plt.ylabel("Theta [rad]")
plt.title("Predicted vs Reference Pendulum Angles")
plt.show()
