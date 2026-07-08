# Differential Drive Robot PID Tracking Simulation

This project simulates a differential drive robot tracking several reference trajectories using a PID-based tracking controller. The simulation is implemented in Python with Pygame visualization.

The program displays the reference trajectory, actual robot path, tracking error, heading error, wheel speeds, saturation status, and the effect of external disturbances.

---

## 1. Features

- Differential drive robot simulation.
- PID-based trajectory tracking.
- Multiple reference trajectories:
  - Circle
  - Ellipse
  - Rounded square
  - Figure-eight
  - Lissajous
  - Sharp square
- Real-time Pygame visualization.
- Position and heading error plots.
- Continuous Gaussian state disturbance.
- Instant kick disturbance.
- Periodic kick disturbance.
- Wheel speed saturation.
- RMS and maximum error display.

---

## 2. Robot Kinematic Model

The robot is modeled using the unicycle kinematic model:

```math
\dot{x} = v \cos(\theta)
```

```math
\dot{y} = v \sin(\theta)
```

```math
\dot{\theta} = \omega
```

where:

- `x, y`: robot position in the global frame.
- `theta`: robot heading angle.
- `v`: linear velocity.
- `omega`: angular velocity.

The commanded linear and angular velocities are converted into left and right wheel speeds using inverse kinematics:

```math
\omega_R = \frac{v + \omega L/2}{r}
```

```math
\omega_L = \frac{v - \omega L/2}{r}
```

where:

```math
r = 0.06 \, m
```

```math
L = 0.36 \, m
```

The wheel speed is limited by:

```math
|\omega_L|, |\omega_R| \leq 24 \, rad/s
```

---

## 3. Tracking Error Definition

The position error is first computed in the global frame:

```math
d_x = x_r - x
```

```math
d_y = y_r - y
```

Then it is transformed into the robot body frame:

```math
e_x = \cos(\theta)d_x + \sin(\theta)d_y
```

```math
e_y = -\sin(\theta)d_x + \cos(\theta)d_y
```

The heading error is:

```math
e_\theta = \mathrm{wrap}(\theta_r - \theta)
```

where:

- `e_x`: longitudinal error along the robot heading direction.
- `e_y`: lateral error with respect to the robot body frame.
- `e_theta`: heading error.

This error representation is suitable for a differential drive robot because the robot cannot move sideways directly. Therefore, the lateral error `e_y` is used to generate angular velocity and steer the robot back to the reference trajectory.

---

## 4. PID Tracking Controller

The PID tracking controller generates two control commands:

```math
v_{cmd}
```

```math
\omega_{cmd}
```

where:

- `v_cmd`: commanded linear velocity.
- `omega_cmd`: commanded angular velocity.

---

### 4.1 Linear Velocity Control

The commanded linear velocity is computed as:

```math
v_{cmd}
=
v_r \cos(e_\theta)
+ K_{Px} e_x
+ K_{Ix} \int e_x \, dt
+ K_{Dx} \frac{d e_x}{dt}
```

where:

- `v_r cos(e_theta)`: feedforward velocity from the reference trajectory.
- `KPx e_x`: proportional term for reducing longitudinal error.
- `KIx ∫e_x dt`: integral term for reducing steady-state error.
- `KDx de_x/dt`: derivative term for damping oscillation.

PID gains used in the code:

```text
KPX = 4.0
KIX = 0.20
KDX = 0.25
```

---

### 4.2 Angular Velocity Control

The commanded angular velocity is computed as:

```math
\omega_{cmd}
=
\omega_r
+ K_{Py} e_y
+ K_{Iy} \int e_y \, dt
+ K_{Dy} \frac{d e_y}{dt}
+ K_{P\theta} \sin(e_\theta)
+ K_{I\theta} \int e_\theta \, dt
+ K_{D\theta} \frac{d e_\theta}{dt}
```

where:

- `omega_r`: reference angular velocity.
- `e_y`: lateral error used to steer the robot back to the path.
- `sin(e_theta)`: heading feedback term, which improves stability for large angle errors.
- PID terms reduce tracking error and improve disturbance rejection.

PID gains used in the code:

```text
KPY  = 7.5
KIY  = 0.10
KDY  = 0.35

KPTH = 5.0
KITH = 0.10
KDTH = 0.20
```

---

## 5. Anti-Windup and Control Saturation

To avoid integral windup, the accumulated integral errors are limited:

```text
INT_X_LIM  = 1.0
INT_Y_LIM  = 1.0
INT_TH_LIM = 0.8
```

The commanded velocities are also saturated:

```text
MAX_V_CMD     = 1.25 m/s
MAX_OMEGA_CMD = 4.5 rad/s
```

After that, the wheel speeds are also saturated:

```math
|\omega_L|, |\omega_R| \leq 24 \, rad/s
```

These limits prevent excessive control commands and improve simulation stability when the robot is affected by disturbances or when wheel speed saturation occurs.

---

## 6. State Disturbance Model

The simulation includes Gaussian state disturbances. After each integration step, noise is added directly to the robot state:

```math
x_{k+1} = x_{k+1} + n_x
```

```math
y_{k+1} = y_{k+1} + n_y
```

```math
\theta_{k+1} = \theta_{k+1} + n_\theta
```

where:

```math
n_x, n_y \sim \mathcal{N}(0, \sigma_{xy}^2)
```

```math
n_\theta \sim \mathcal{N}(0, \sigma_{\theta}^2)
```

Available noise levels:

```text
OFF  : no noise
LOW  : small noise
MED  : medium noise
HIGH : large noise
```

The simulation also includes a kick disturbance mode. This mode applies a sudden position and heading disturbance to test how quickly the PID controller can drive the robot back to the desired trajectory.

---

## 7. Reference Trajectories

The simulation supports several reference trajectories:

```text
1. Circle
2. Ellipse
3. Rounded square
4. Figure-eight
5. Lissajous
6. Sharp square
```

Each trajectory provides:

- Reference position: `x_r`, `y_r`
- Reference heading: `theta_r`
- Reference linear velocity: `v_r`
- Reference angular velocity: `omega_r`

The reference heading is obtained from the tangent direction of the trajectory:

```math
\theta_r = \mathrm{atan2}(\dot{y}_r, \dot{x}_r)
```

The reference linear velocity is:

```math
v_r = \sqrt{\dot{x}_r^2 + \dot{y}_r^2}
```

The reference angular velocity is computed from the trajectory curvature:

```math
\omega_r
=
\frac{\dot{x}_r \ddot{y}_r - \dot{y}_r \ddot{x}_r}
{\dot{x}_r^2 + \dot{y}_r^2}
```

---

## 8. Project Structure

```text
.
├── diff_drive_core.py
└── robot_with_pid.py
```

### `diff_drive_core.py`

This file contains the main simulation logic:

- Robot parameters.
- Differential drive kinematics.
- Reference trajectory generation.
- Body-frame tracking error.
- PID tracking controller.
- State disturbance model.
- Simulation update step.

### `robot_with_pid.py`

This file contains the graphical interface:

- Pygame visualization.
- Robot animation.
- Reference path drawing.
- Actual path drawing.
- Error plots.
- Keyboard control.
- Noise and disturbance interaction.

Make sure the core file is named:

```text
diff_drive_core.py
```

because the GUI imports it using:

```python
from diff_drive_core import ...
```

---

## 9. Installation

Install the required Python packages:

```bash
pip install numpy pygame
```

or:

```bash
pip3 install numpy pygame
```

---

## 10. Running the Simulation

Run the GUI file:

```bash
python robot_with_pid.py
```

or:

```bash
python3 robot_with_pid.py
```

After running, the simulation window will show:

- Orange line: reference trajectory.
- Blue line: actual robot path.
- Red point: current reference point.
- Right panel: position error, heading error, RMS error, maximum error, wheel speeds, and disturbance status.

---

## 11. Keyboard Controls

```text
1       : Circle trajectory
2       : Ellipse trajectory
3       : Rounded square trajectory
4       : Figure-eight trajectory
5       : Lissajous trajectory
6       : Sharp square trajectory

O       : Enable/disable initial offset
N       : Enable/disable continuous state noise
+ / -   : Increase/decrease noise level
B       : Apply instant kick disturbance
M       : Enable/disable periodic kick disturbance
R       : Reset simulation
SPACE   : Pause/resume simulation
ESC     : Quit
```

---

## 12. Displayed Metrics

The simulation displays the following tracking metrics:

```text
Position error
Heading error
RMS position error
Maximum position error
RMS heading error
Maximum heading error
Left wheel speed
Right wheel speed
Linear velocity
Angular velocity
Saturation status
Noise level
Disturbance status
```

The position tracking error is:

```math
e_p = \sqrt{(x_r - x)^2 + (y_r - y)^2}
```

The RMS position error is:

```math
e_{RMS}
=
\sqrt{
\frac{1}{N}
\sum_{k=1}^{N}
e_p(k)^2
}
```

The RMS heading error is:

```math
e_{\theta,RMS}
=
\sqrt{
\frac{1}{N}
\sum_{k=1}^{N}
e_\theta(k)^2
}
```

---

## 13. Simulation Purpose

The purpose of this simulation is to evaluate the trajectory tracking performance of a differential drive robot using a PID controller.

The controller combines:

- Feedforward reference velocity.
- PID feedback for longitudinal error.
- PID feedback for lateral error.
- PID feedback for heading error.
- Control saturation.
- Anti-windup limitation.
- Disturbance rejection.

When the robot deviates from the desired trajectory due to initial offset, Gaussian noise, or sudden kick disturbance, the PID controller adjusts the linear and angular velocities to bring the robot back to the reference path.

This simulation can be used to study:

- Trajectory tracking performance.
- Effect of PID gains.
- Effect of reference trajectory shape.
- Effect of state disturbances.
- Effect of wheel speed saturation.
- Recovery response after sudden disturbance.

---

