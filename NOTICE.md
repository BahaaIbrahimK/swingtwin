# Third-party code and license exceptions

The repository is released under the MIT License (see `LICENSE`), except for:

| Path | Origin | License |
|---|---|---|
| `twin_core/firmware/` | Python translation of Bitcraze's [crazyflie-firmware](https://github.com/bitcraze/crazyflie-firmware) 2026.08 (Copyright (C) Bitcraze AB) | GNU GPL-3.0 (`twin_core/firmware/COPYING`, `twin_core/firmware/NOTICE.md`) |
| `swingsim/static/vendor/three/` | [three.js](https://threejs.org/) | MIT (`swingsim/static/vendor/three/LICENSE`) |

Rotor, motor and inertia parameters are taken from Gräfe et al., *How to Model Your Crazyflie Brushless*
(arXiv:2603.05944) and are cited in `configs/`.

"Crazyflie" is a trademark of Bitcraze AB. This project is not affiliated with or endorsed by Bitcraze AB.
