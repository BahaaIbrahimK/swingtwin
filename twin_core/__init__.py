"""SwingTwin core: models, identification and estimation for a Crazyflie 2.1 Brushless
carrying a cable-suspended payload.

Conventions used everywhere in this package (they match the Crazyflie firmware):
- World frame: x forward, y left, z up (ENU-like), metres, gravity along -z.
- Body frame: x forward, y left, z up through the rotor plane.
- Attitude: unit quaternion (qx, qy, qz, qw), body-to-world. Never Euler angles from the
  logs (the logged stateEstimate.pitch has an inverted sign).
- SI units internally. Log units (g, deg/s, rpm) are converted only at the I/O boundary.
"""

__version__ = "0.1.0"
