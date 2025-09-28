# Physics-Informed Neural Networks (PINNs) Portfolio

This repository contains three research projects using Physics-Informed Neural Networks (PINNs) implemented with [DeepXDE](https://github.com/lululxvi/deepxde) and TensorFlow.

Each project demonstrates a different application of PINNs in modeling physical systems.

---

## Projects

### 1. Double Pendulum with Fourier Features
- **Description:** Predicts the angular positions of a double pendulum over time using a PINN.  
- **Features:**
  - Solves the coupled non-linear ODE system of the double pendulum for non-trivial initial conditions.
  - Comparison with analytical and numerical solutions using `scipy.integrate.solve_ivp`.
  - **Files:**
  - `double_pendulum.py`
  - Plots: `double_pendulum_plot.png`, `double_pendulum_plot2.png`, `double_pendulum_plot6.png`, `double_pendulum_plot7.png`.

---

### 2. Non-linear Stationary Heat Equation
- **Description:** Solves a 1D stationary heat equation with non-linear parametrized thermal conductivity.  
- **Features:**
  - Uses PINNs to approximate the temperature distribution.
  - Compares with the analytical solution.
  - Sets-up an optimization framework using the surrogate model.
- **Files:**
  - `nonlinear_heat.py`
  - Plots: `non-lin1.png`, `non-lin2.png`, `non-lin3.png`, `non-lin4.png`

---

### 3. Flow Past a Cylinder (Navier–Stokes)
- **Description:** Simulates incompressible laminar flow around a cylinder using PINNs.  
- **Features:**
  - Solves the 2D Navier–Stokes equations for velocity and pressure.
  - Visualizes velocity components, magnitude, and vector fields.
- **Files:**
  - `flow_cylinder.py`
  - Plots: `velocity_pressure.png`, `velocity_magnitude_field.png`, `velocity_vector_field.png`.

---

## Installation

1. Clone this repository:
```bash
git clone https://github.com/your-username/pinns-portfolio.git
cd pinns-portfolio
