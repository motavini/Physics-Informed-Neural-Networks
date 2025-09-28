"""
Flow past a cylinder using PINNs (Navier-Stokes equations)
"""

import deepxde as dde
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Problem parameters
# -------------------------------
Re = 20                   # Reynolds number
R = 0.1                   # Cylinder radius
hole_center = (0.33, 0.33)

weight_inlet = 10
weight_cylinder = 100
learning_rate = 1e-3
num_dense_layers = 4
num_dense_nodes = 350

# -------------------------------
# PDE system (Navier-Stokes)
# -------------------------------
def pde(x, u):
    u_vel, v_vel, p = u[:, 0:1], u[:, 1:2], u[:, 2:]

    # First derivatives
    u_vel_x = dde.grad.jacobian(u, x, i=0, j=0)
    u_vel_y = dde.grad.jacobian(u, x, i=0, j=1)
    v_vel_x = dde.grad.jacobian(u, x, i=1, j=0)
    v_vel_y = dde.grad.jacobian(u, x, i=1, j=1)
    p_x = dde.grad.jacobian(u, x, i=2, j=0)
    p_y = dde.grad.jacobian(u, x, i=2, j=1)

    # Second derivatives
    u_vel_xx = dde.grad.hessian(u, x, component=0, i=0, j=0)
    u_vel_yy = dde.grad.hessian(u, x, component=0, i=1, j=1)
    v_vel_xx = dde.grad.hessian(u, x, component=1, i=0, j=0)
    v_vel_yy = dde.grad.hessian(u, x, component=1, i=1, j=1)

    # Momentum and continuity equations
    momentum_x = u_vel * u_vel_x + v_vel * u_vel_y + p_x - 1 / Re * (u_vel_xx + u_vel_yy)
    momentum_y = u_vel * v_vel_x + v_vel * v_vel_y + p_y - 1 / Re * (v_vel_xx + v_vel_yy)
    continuity = u_vel_x + v_vel_y

    return [momentum_x, momentum_y, continuity]

# -------------------------------
# Geometry and boundaries
# -------------------------------
rectangle = dde.geometry.Rectangle(xmin=[0, 0], xmax=[1, 0.66])
cylinder = dde.geometry.geometry_2d.Disk(hole_center, R)
domain = dde.geometry.csg.CSGDifference(rectangle, cylinder)

def boundary_inflow(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0], 0)

def boundary_inner(x, on_boundary):
    return on_boundary and cylinder.on_boundary(x)

# Boundary conditions
boundary_inlet_u = dde.icbc.DirichletBC(domain, lambda x: 1, boundary_inflow, component=0)
boundary_inlet_v = dde.icbc.DirichletBC(domain, lambda x: 0, boundary_inflow, component=1)
boundary_cylinder_u = dde.icbc.DirichletBC(domain, lambda x: 0, boundary_inner, component=0)
boundary_cylinder_v = dde.icbc.DirichletBC(domain, lambda x: 0, boundary_inner, component=1)

# -------------------------------
# Data for PINN
# -------------------------------
data = dde.data.PDE(
    domain,
    pde,
    [boundary_cylinder_u, boundary_cylinder_v, boundary_inlet_u, boundary_inlet_v],
    num_domain=2000,
    num_boundary=2000,
    num_test=1000,
)

# -------------------------------
# Neural network
# -------------------------------
net = dde.nn.FNN([2] + [num_dense_nodes]*num_dense_layers + [3], "tanh", "Glorot uniform")
model = dde.Model(data, net)

# Compile and train
model.compile("adam", lr=learning_rate)
model.train(iterations=30000)

model.compile("L-BFGS")
losshistory, train_state = model.train()

dde.saveplot(losshistory, train_state, issave=True, isplot=True)

# -------------------------------
# Post-processing: visualize results
# -------------------------------
resolution = 400
x = np.linspace(0, 1, resolution)
y = np.linspace(0, 0.66, resolution)
X, Y = np.meshgrid(x, y)
input_data = np.column_stack((X.flatten(), Y.flatten()))

predictions = model.predict(input_data)
u = predictions[:, 0].reshape(X.shape)
v = predictions[:, 1].reshape(X.shape)
p_field = predictions[:, 2].reshape(X.shape)

# Mask inside cylinder
hole_mask = (X - hole_center[0])**2 + (Y - hole_center[1])**2 <= R**2
u[hole_mask] = np.nan
v[hole_mask] = np.nan
p_field[hole_mask] = np.nan

# Velocity components
plt.figure(figsize=(19, 4))
plt.subplot(1, 3, 1)
plt.contourf(X, Y, u, cmap='inferno')
plt.colorbar()
plt.title('Velocity Component u')

plt.subplot(1, 3, 2)
plt.contourf(X, Y, v, cmap='inferno')
plt.colorbar()
plt.title('Velocity Component v')

plt.subplot(1, 3, 3)
plt.contourf(X, Y, p_field, cmap='inferno')
plt.colorbar()
plt.title('Pressure')

plt.tight_layout()
plt.savefig('velocity_pressure.png')
plt.show()

# Velocity magnitude
plt.figure(figsize=(11, 6))
plt.contourf(X, Y, np.sqrt(u**2 + v**2), cmap='inferno')
plt.colorbar()
plt.title('Velocity Magnitude')
plt.savefig('velocity_magnitude_field.png')
plt.show()

# Velocity vectors
plt.figure()
plt.streamplot(X, Y, u, v, density=1, linewidth=None, broken_streamlines=False)
plt.title('Velocity Vector Field')
plt.tight_layout()
plt.savefig('velocity_vector_field.png')
plt.show()
