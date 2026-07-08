## Differential Drive Robot PID Tracking Simulation

This project simulates a differential drive robot tracking different reference trajectories using a PID-based tracking controller. The simulation is built with Python and Pygame. It visualizes the reference path, actual robot path, position error, heading error, wheel speeds, control saturation, and the effect of external disturbances.

---

## 1. Robot Kinematic Model

The differential drive robot is modeled using the unicycle kinematic model:

$$
\dot{x} = v\cos\theta
$$

$$
\dot{y} = v\sin\theta
$$

$$
\dot{\theta} = \omega
$$

where:

* (x, y): robot position in the global frame.
* (\theta): robot heading angle.
* (v): linear velocity.
* (\omega): angular velocity.

The inverse kinematics convert the commanded linear and angular velocities into left and right wheel speeds:

$$
\omega_R = \frac{v + \omega L/2}{r}
$$

$$
\omega_L = \frac{v - \omega L/2}{r}
$$

where:

$$
r = 0.06,m
$$

$$
L = 0.36,m
$$

The wheel speed is limited by:

$$
|\omega_L|, |\omega_R| \leq 24,rad/s
$$

---

## 2. Tracking Error Definition

The tracking error is transformed from the global frame into the robot body frame:

$$
d_x = x_r - x
$$

$$
d_y = y_r - y
$$

$$
e_x = \cos\theta d_x + \sin\theta d_y
$$

$$
e_y = -\sin\theta d_x + \cos\theta d_y
$$

$$
e_\theta = \theta_r - \theta
$$

where:

* (e_x): longitudinal error along the robot heading direction.
* (e_y): lateral error with respect to the robot body frame.
* (e_\theta): heading error.

This error representation is suitable for a differential drive robot because the robot cannot move sideways directly. Therefore, the lateral error (e_y) is used to generate angular velocity and rotate the robot back toward the reference trajectory.

---

## 3. PID Tracking Controller

The controller generates two main control commands:

$$
v_{cmd}
$$

$$
\omega_{cmd}
$$

### Linear Velocity Control

$$
v_{cmd}
=======

v_r\cos(e_\theta)
+
K_{Px}e_x
+
K_{Ix}\int e_xdt
+
K_{Dx}\frac{de_x}{dt}
$$

where:

* (v_r\cos(e_\theta)): feedforward velocity from the reference trajectory.
* (K_{Px}e_x): proportional term for reducing longitudinal error.
* (K_{Ix}\int e_xdt): integral term for reducing steady-state error.
* (K_{Dx}\frac{de_x}{dt}): derivative term for damping oscillation.

PID gains:

```text
KPX = 4.0
KIX = 0.20
KDX = 0.25
```

### Angular Velocity Control

$$
\omega_{cmd}
============

\omega_r
+
K_{Py}e_y
+
K_{Iy}\int e_ydt
+
K_{Dy}\frac{de_y}{dt}
+
K_{P\theta}\sin(e_\theta)
+
K_{I\theta}\int e_\theta dt
+
K_{D\theta}\frac{de_\theta}{dt}
$$

where:

* (\omega_r): reference angular velocity.
* (e_y): lateral error used to steer the robot back to the path.
* (\sin(e_\theta)): heading feedback term, which improves stability for large angle errors.
* The PID terms reduce tracking error and improve disturbance rejection.

PID gains:

```text
KPY  = 7.5
KIY  = 0.10
KDY  = 0.35

KPTH = 5.0
KITH = 0.10
KDTH = 0.20
```

---

## 4. Anti-Windup and Control Limits

To avoid integral windup, the accumulated errors are limited:

```text
INT_X_LIM  = 1.0
INT_Y_LIM  = 1.0
INT_TH_LIM = 0.8
```

The control commands are also saturated:

```text
MAX_V_CMD     = 1.25 m/s
MAX_OMEGA_CMD = 4.5 rad/s
```

These limits prevent excessive control actions and improve simulation stability when the robot is affected by disturbances or wheel speed saturation.

---

## 5. State Disturbance Model

The simulation includes Gaussian state disturbances:

$$
x_{k+1} = x_{k+1} + n_x
$$

$$
y_{k+1} = y_{k+1} + n_y
$$

$$
\theta_{k+1} = \theta_{k+1} + n_\theta
$$

The available disturbance levels are:

```text
OFF  : no disturbance
LOW  : small disturbance
MED  : medium disturbance
HIGH : large disturbance
```

The simulation also includes a kick disturbance mode. This adds a sudden position and heading disturbance to evaluate how fast the PID controller can drive the robot back to the desired trajectory.

---

## 6. Project Structure

```text
.
├── diff_drive_core.py
└── robot_with_pid.py
```

### `diff_drive_core.py`

This file contains:

* Robot parameters.
* Differential drive kinematics.
* Reference trajectory generation.
* Body-frame tracking error.
* PID controller.
* State disturbance model.
* Simulation update step.

### `robot_with_pid.py`

This file contains:

* Pygame visualization.
* Robot animation.
* Reference and actual path display.
* Error graphs.
* Keyboard control.
* Noise and disturbance interaction.

Make sure the core file is named:

```text
diff_drive_core.py
```

because the GUI imports it using:

```python
from diff_drive_core import ...
```

---

## 7. Installation

Install the required Python packages:

```bash
pip install numpy pygame
```

---

## 8. Running the Simulation

Run the GUI file:

```bash
python robot_with_pid.py
```

or:

```bash
python3 robot_with_pid.py
```

After running, the simulation window will show:

* Orange line: reference trajectory.
* Blue line: actual robot path.
* Red point: current reference point.
* Right panel: position error, heading error, RMS error, maximum error, wheel speeds, and disturbance status.

---

## 9. Keyboard Controls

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

## 10. Simulation Purpose

The main purpose of this simulation is to evaluate the trajectory tracking performance of a differential drive robot using a PID controller. The controller uses body-frame tracking errors and combines feedforward reference velocities with PID feedback correction.

When the robot deviates from the desired trajectory due to initial offset, Gaussian noise, or sudden kick disturbance, the PID controller adjusts the linear and angular velocities to bring the robot back to the reference path.

The simulation can be used to observe:

* Trajectory tracking performance.
* Position error.
* Heading error.
* RMS and maximum tracking error.
* Wheel speed saturation.
* Disturbance rejection capability.
* Effect of different reference trajectories.
