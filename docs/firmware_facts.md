# Crazyflie 2.1 Brushless: firmware and model facts for the simulator

Compiled 2026-10-17 from primary sources. Every value carries a source. Labels used:

- **DERIVED**: I computed it from the cited values. It is not stated verbatim in the source.
- **UNVERIFIED**: I could not confirm it from a primary source.
- `Lnn` means line nn of the file at the pinned commit.

## 0. Sources and versions

| Source | Version used | Link |
|---|---|---|
| `bitcraze/crazyflie-firmware` | Tag **2026.08** exists. It is also the latest release (published 2026-08-20). The tag points to commit `54f31e243a0b28b67efef5ba20dbb6d9890a5478`, and the downloaded tarball header carries the same commit id. | https://github.com/bitcraze/crazyflie-firmware/tree/54f31e243a0b28b67efef5ba20dbb6d9890a5478 |
| Paper | arXiv:2603.05944**v1**, the only version (submitted 6 Mar 2026). A. Gräfe, C. Scherer, W. Hönig, S. Trimpe, "How to Model Your Crazyflie Brushless", accepted at ICRA 2026. arXiv has no HTML rendering, so the PDF was used. | https://arxiv.org/abs/2603.05944 , https://arxiv.org/pdf/2603.05944v1 |
| Crazyflow | `learnsyslab/crazyflow` `main` at `c95f69bc54f830e859fee4ac5734bf571acd81f3` ("Release version 0.4.0", 2026-10-14). The GitHub API returns "Moved Permanently" for `utiasDSL/crazyflow`. | https://github.com/learnsyslab/crazyflow/tree/c95f69bc54f830e859fee4ac5734bf571acd81f3 |
| Supplementary: the paper's code | `Data-Science-in-Mechanical-Engineering/CrazyflieBrushJAX` `main` at `5e449f116b03218e803e728f2a9d8f68f60b05fe`. The paper links this repo. | https://github.com/Data-Science-in-Mechanical-Engineering/CrazyflieBrushJAX/tree/5e449f116b03218e803e728f2a9d8f68f60b05fe |
| Supplementary: Bitcraze | "The Coordinate System of the Crazyflie 2.x" web page, and the Crazyflie 2.1 Brushless datasheet Rev 3 | https://www.bitcraze.io/documentation/system/platform/cf2-coordinate-system/ , https://www.bitcraze.io/documentation/hardware/crazyflie_2_1_brushless/crazyflie_2_1_brushless-datasheet.pdf |

Permalink prefix for firmware files: `FW = https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478`

**Frames.** The body frame is x forward, y left, z up. The Bitcraze coordinate-system page says: "The body coordinate system (x, y, z) is right-handed with x-forward, y-left, z-up". In the firmware, `state->attitude.pitch` uses the *legacy* sign, so positive pitch means nose up. Source: "deg (legacy CF2 body coordinate system, where pitch is inverted)" in [stabilizer_types.h L178](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/interface/stabilizer_types.h#L178). The Bitcraze page agrees: "a positive pitch raises the drone's nose" (reported Euler angles only).

---

## Q1. Platform defaults for the Brushless (`cf21bl`)

### 1.1 Full content of `src/platform/interface/platform_defaults_cf21bl.h`

Permalink: [FW/src/platform/interface/platform_defaults_cf21bl.h](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/platform/interface/platform_defaults_cf21bl.h). The block below is verbatim, with line numbers added.

```c
  1 /**
  2  * ,---------,       ____  _ __
  3  * |  ,-^-,  |      / __ )(_) /_______________ _____  ___
  4  * | (  O  ) |     / __  / / __/ ___/ ___/ __ `/_  / / _ \
  5  * | / ,--´  |    / /_/ / / /_/ /__/ /  / /_/ / / /_/  __/
  6  *    +------`   /_____/_/\__/\___/_/   \__,_/ /___/\___/
  7  *
  8  * Crazyflie control firmware
  9  *
 10  * Copyright (C) 2024 Bitcraze AB
 11  *
 12  * This program is free software: you can redistribute it and/or modify
 13  * it under the terms of the GNU General Public License as published by
 14  * the Free Software Foundation, in version 3.
 15  *
 16  * This program is distributed in the hope that it will be useful,
 17  * but WITHOUT ANY WARRANTY; without even the implied warranty of
 18  * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 19  * GNU General Public License for more details.
 20  *
 21  * You should have received a copy of the GNU General Public License
 22  * along with this program. If not, see <http://www.gnu.org/licenses/>.
 23  *
 24  *
 25  * platform_defaults_cf21bl.h - platform specific default values for the cf2.1 brushless platform
 26  */
 27
 28 #pragma once
 29
 30 #ifndef __INCLUDED_FROM_PLATFORM_DEFAULTS__
 31 #pragma GCC error "Do not include this file directly, include platform_defaults.h instead."
 32 #endif
 33
 34 // Defines for default values in the cf2 platform
 35
 36 // Default values for battery limits
 37 #define DEFAULT_BAT_LOW_VOLTAGE 3.35f
 38 #define DEFAULT_BAT_CRITICAL_LOW_VOLTAGE 3.0f
 39 #define DEFAULT_BAT_LOW_DURATION_TO_TRIGGER_SEC 5
 40
 41 // Default value for system shutdown in minutes after radio silence.
 42 // Requires kbuild config ENABLE_AUTO_SHUTDOWN to be activated.
 43 #define DEFAULT_SYSTEM_SHUTDOWN_TIMEOUT_MIN 5
 44
 45 // Drone physical constants
 46 #define ARM_LENGTH 0.050f  // m
 47 // The Crazyflie 2.1 Brushless with propeller guards, 350mAh battery, and Lighthouse deck weights 39.3g.
 48 // Update this value with the mass of your specific setup either here or in menuconfig.
 49 #if defined(CONFIG_MODIFIED_CF_MASS) && (CONFIG_MODIFIED_CF_MASS >= 0)
 50     #define CF_MASS (CONFIG_MODIFIED_CF_MASS / 1000000.0f)
 51 #else
 52     #define CF_MASS 0.0393f  // kg
 53 #endif
 54
 55 #ifdef CONFIG_ENABLE_THRUST_BAT_COMPENSATED
 56     // Minimum and maximum thrust per motor
 57     // Note: The maximum thrust is a trade-off between consistency of thrust over all battery levels
 58     // and maximum performance with a full battery. Increase this value at your own risk. More info
 59     // in this PR: https://github.com/bitcraze/crazyflie-firmware/pull/1526
 60     // or this blog post: https://www.bitcraze.io/2025/10/keeping-thrust-consistent-as-the-battery-drains/
 61     #define THRUST_MIN      0.02136263065537499f  // N (per motor)
 62     #ifdef CONFIG_THRUST_BAT_COMPENSATION_MAX_THRUST
 63         #define THRUST_MAX (CONFIG_THRUST_BAT_COMPENSATION_MAX_THRUST / 1000.0f)  // N (per motor)
 64     #else
 65         #define THRUST_MAX      0.2f  // N (per motor)
 66     #endif
 67     // Thrust curve coefficients (per motor)
 68     #define VMOTOR2THRUST0  -0.014058926705279723f
 69     #define VMOTOR2THRUST1  0.04265273261724981f
 70     #define VMOTOR2THRUST2  0.0018327760144017432f
 71     #define VMOTOR2THRUST3  0.0020576974784587178f
 72     #define THRUST2TORQUE   0.00569278844371417f
 73 #endif
 74
 75
 76 // Default PID gains
 77 #define PID_ROLL_RATE_KP 200.0
 78 #define PID_ROLL_RATE_KI 400.0
 79 #define PID_ROLL_RATE_KD 2.5
 80 #define PID_ROLL_RATE_KFF 0.0
 81 #define PID_ROLL_RATE_INTEGRATION_LIMIT 33.3
 82
 83 #define PID_PITCH_RATE_KP 200.0
 84 #define PID_PITCH_RATE_KI 400.0
 85 #define PID_PITCH_RATE_KD 2.5
 86 #define PID_PITCH_RATE_KFF 0.0
 87 #define PID_PITCH_RATE_INTEGRATION_LIMIT 33.3
 88
 89 #define PID_YAW_RATE_KP 120.0
 90 #define PID_YAW_RATE_KI 16.7
 91 #define PID_YAW_RATE_KD 0.0
 92 #define PID_YAW_RATE_KFF 0.0
 93 #define PID_YAW_RATE_INTEGRATION_LIMIT 166.7
 94
 95 #define PID_ROLL_KP 6.0
 96 #define PID_ROLL_KI 3.0
 97 #define PID_ROLL_KD 0.0
 98 #define PID_ROLL_KFF 0.0
 99 #define PID_ROLL_INTEGRATION_LIMIT 20.0
100
101 #define PID_PITCH_KP 6.0
102 #define PID_PITCH_KI 3.0
103 #define PID_PITCH_KD 0.0
104 #define PID_PITCH_KFF 0.0
105 #define PID_PITCH_INTEGRATION_LIMIT 20.0
106
107 #define PID_YAW_KP 6.0
108 #define PID_YAW_KI 1.0
109 #define PID_YAW_KD 0.35
110 #define PID_YAW_KFF 0.0
111 #define PID_YAW_INTEGRATION_LIMIT 360.0
112
113 #define PID_VEL_X_KP 25.0f
114 #define PID_VEL_X_KI 1.0f
115 #define PID_VEL_X_KD 0.0f
116 #define PID_VEL_X_KFF 0.0f
117
118 #define PID_VEL_Y_KP 25.0f
119 #define PID_VEL_Y_KI 1.0f
120 #define PID_VEL_Y_KD 0.0f
121 #define PID_VEL_Y_KFF 0.0f
122
123 #define PID_VEL_Z_KP 25.0f
124 #define PID_VEL_Z_KI 15.0f
125 #define PID_VEL_Z_KD 0.0f
126 #define PID_VEL_Z_KFF 0.0f
127
128 #define PID_VEL_Z_KP_BARO_Z_HOLD 3.0f
129 #define PID_VEL_Z_KI_BARO_Z_HOLD 1.0f
130 #define PID_VEL_Z_KD_BARO_Z_HOLD 1.5f
131 #define PID_VEL_Z_KFF_BARO_Z_HOLD 0.0f
132
133 #define PID_VEL_ROLL_MAX 20.0f
134 #define PID_VEL_PITCH_MAX 20.0f
135 #define PID_VEL_THRUST_BASE 30000.0f
136 #define PID_VEL_THRUST_BASE_BARO_Z_HOLD 38000.0f
137 #define PID_VEL_THRUST_MIN 20000.0f
138
139 #define PID_POS_X_KP 2.0f
140 #define PID_POS_X_KI 0.0f
141 #define PID_POS_X_KD 0.0f
142 #define PID_POS_X_KFF 0.0f
143
144 #define PID_POS_Y_KP 2.0f
145 #define PID_POS_Y_KI 0.0f
146 #define PID_POS_Y_KD 0.0f
147 #define PID_POS_Y_KFF 0.0f
148
149 #define PID_POS_Z_KP 2.0f
150 #define PID_POS_Z_KI 0.5f
151 #define PID_POS_Z_KD 0.0f
152 #define PID_POS_Z_KFF 0.0f
153
154 #define PID_POS_VEL_X_MAX 1.0f
155 #define PID_POS_VEL_Y_MAX 1.0f
156 #define PID_POS_VEL_Z_MAX 1.0f
```

### 1.2 `cf21bl` build configuration (defconfig and Kconfig defaults)

| Item | Value | Source |
|---|---|---|
| defconfig | `CONFIG_PLATFORM_CF21BL=y`, `CONFIG_MOTORS_REQUIRE_ARMING=y`, `CONFIG_MOTORS_ESC_PROTOCOL_DSHOT=y`. That is the whole file. | [configs/cf21bl_defconfig L1-4](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/configs/cf21bl_defconfig#L1-L4) |
| `PLATFORM_CF21BL` | selects `SENSORS_BMI088_BMP3XX` and `MOTORS_REQUIRE_ARMING` | [Kconfig L65-68](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/Kconfig#L65-L68) |
| `ENABLE_THRUST_BAT_COMPENSATED` | **y** by default (depends on CF2 or CF21BL) | [Kconfig L86-89](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/Kconfig#L86-L89) |
| `THRUST_BAT_COMPENSATION_MAX_THRUST` | **200** mN per motor by default, allowed range 150-250. So `THRUST_MAX = 200/1000 = 0.2 N` (cf21bl.h L62-63). | [Kconfig L115-119](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/Kconfig#L115-L119) |
| `MODIFY_CF_MASS` | n by default. `MODIFIED_CF_MASS` depends on it (default 39300 mg for CF21BL). So in a default build `CF_MASS = 0.0393 kg` (cf21bl.h L52). | [Kconfig L124-137](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/Kconfig#L124-L137) |
| Mass usage | The Kconfig help says the mass is "only used by these non-default controllers: Mellinger, Brescianini and Lee". `CF_MASS` does not appear in the PID controller files. | [Kconfig L128-130](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/Kconfig#L128-L130) |
| Default controller | The choice defaults to `CONTROLLER_AUTO_SELECT`, which resolves to `DEFAULT_CONTROLLER ControllerTypePID` | [src/modules/src/Kconfig L3-5](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/Kconfig#L3-L5), [controller.c L14, L46-61](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/controller.c#L14-L61) |
| `CONTROLLER_PID_FILTER_ALL`, `CONTROLLER_PID_IMPROVED_BARO_Z_HOLD` | Off. They depend on the explicit `CONTROLLER_PID` choice, which is not the default. | [src/modules/src/Kconfig L18-28](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/Kconfig#L18-L28) |
| DSHOT bit rate | 300 kHz by default (`MOTORS_DSHOT_PWM_300KHZ`). The protocol string is "BIDIR-DSHOT300". | [src/modules/src/Kconfig L154-157](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/Kconfig#L154-L157), [motors.h L105-111](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/interface/motors.h#L105-L111) |
| Bidirectional DSHOT (RPM telemetry) | **y** by default | [src/modules/src/Kconfig L170-173](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/Kconfig#L170-L173) |
| `MOTORS_NBR_OF_POLES` | **12** (range 2-24) | [src/modules/src/Kconfig L213-217](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/Kconfig#L213-L217) |
| `MOTORS_DEFAULT_IDLE_THRUST` | **7000** (PWM-ratio units 0-65535, range 0-15000). Applies only when arming is required. | [src/modules/src/Kconfig L228-232](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/Kconfig#L228-L232) |
| Arming RPM check | min 1000 rpm, max 3500 rpm, for 200 ms. Motor-not-responding threshold 500 rpm. | [src/modules/src/Kconfig L177-208](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/Kconfig#L177-L208) |
| Power distribution | `POWER_DISTRIBUTION_QUADROTOR` (the default, valid for CF21BL) | [src/modules/src/Kconfig L263-270](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/Kconfig#L263-L270) |
| Platform/motor map | device type "C21B", `motorMapCF21Brushless`. M1-M4 map to PA1 TIM2_CH2, PB11 TIM2_CH4, PA15 TIM2_CH1 and PB10 TIM2_CH3 (all `_BRUSHLESS_OD`). | [platform_cf21bl.c L38-44](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/platform/src/platform_cf21bl.c#L38-L44), [motors_def.c L807-813](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/src/motors_def.c#L807-L813) |

### 1.3 Generic `platform_defaults.h` values the Brushless build uses (not overridden)

File: [FW/src/platform/interface/platform_defaults.h](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/platform/interface/platform_defaults.h)

| Macro | Value | Lines | Notes |
|---|---|---|---|
| `IMU_PHI`, `IMU_THETA`, `IMU_PSI` | 0, 0, 0 deg | L86-94 | IMU alignment to the airframe, so the rotation is identity |
| `ATTITUDE_LPF_CUTOFF_FREQ` / `ATTITUDE_LPF_ENABLE` | 15 Hz / **false** | L97-102 | Attitude-PID D-term filter |
| `ATTITUDE_{ROLL,PITCH,YAW}_RATE_LPF_CUTOFF_FREQ` / `ATTITUDE_RATE_LPF_ENABLE` | 30 Hz each / **false** | L103-114 | Rate-PID D-term filter |
| `ATTITUDE_RATE_FF_YAW` | 0 | L115-117 | Not referenced by any `.c` file in 2026.08 (grep) |
| `YAW_MAX_DELTA` | 0 (disabled) | L118-120 | |
| `PID_POS_XY_FILT_ENABLE` / `_CUTOFF` | true / 20 Hz | L122-127 | |
| `PID_POS_Z_FILT_ENABLE` / `_CUTOFF` | true / 20 Hz | L128-133 | |
| `PID_VEL_XY_FILT_ENABLE` / `_CUTOFF` | true / 20 Hz | L134-139 | |
| `PID_VEL_Z_FILT_ENABLE` / `_CUTOFF` | true / 20 Hz | L140-145 | |
| `PID_VEL_Z_FILT_CUTOFF_BARO_Z_HOLD` | 0.7 Hz | L146-148 | Used only with IMPROVED_BARO_Z_HOLD, which is off |
| Tumble check | enabled. Accepted tilt acc_z 0.5 (comment "60 degrees tilt (when stationary)") for 1000 ms. Upside-down acc_z -0.2 for 100 ms. | L150-172 | |
| `PREFLIGHT_TIMEOUT_MS` / `LANDING_TIMEOUT_MS` / `ARMING_SPINUP_TIMEOUT_MS` | 30000 / 3000 / 2000 ms | L174-187 | |
| `DRAG_B_X/Y/Z` | 0 N·s/m | L249-258 | |
| `CENTER_OF_PRESSURE_X/Y/Z` | 0 m | L260-269 | |
| Fallbacks overridden by cf21bl | `ARM_LENGTH 0.046`, `CF_MASS 0.029`, `VMOTOR2THRUST* 0`, `THRUST_MIN 0.02`, `THRUST_MAX 0.1125`, `THRUST2TORQUE 0.005964552` | L52-83 | These apply to cf21bl **only if** `ENABLE_THRUST_BAT_COMPENSATED` is turned off. |

### 1.4 Resolved physical and thrust constants (default cf21bl build)

| Quantity | Value | Units | Source |
|---|---|---|---|
| `CF_MASS` | 0.0393 | kg | cf21bl.h L47-52. The comment there describes the setup as "with propeller guards, 350mAh battery, and Lighthouse deck". |
| `ARM_LENGTH` | 0.050 | m (motor-to-centre distance) | cf21bl.h L46. Used only by the force/torque mixer, as `arm = 0.707106781f * ARM_LENGTH` = 0.035355 m (DERIVED). See [power_distribution_quadrotor.c L98](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/power_distribution_quadrotor.c#L98). |
| `THRUST_MAX` | 0.2 | N per motor | cf21bl.h L62-63 with Kconfig default 200 mN |
| `THRUST_MIN` | 0.02136263065537499 | N per motor | cf21bl.h L61 |
| `VMOTOR2THRUST0..3` | -0.014058926705279723, 0.04265273261724981, 0.0018327760144017432, 0.0020576974784587178 | thrust [N] = c0 + c1·Vm + c2·Vm² + c3·Vm³, where Vm is the motor voltage [V] | cf21bl.h L68-71. The polynomial form follows from the inversion code in [motors.c L205-216](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/src/motors.c#L205-L216) and [docs/functional-areas/battery_compensation.md L49](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/docs/functional-areas/battery_compensation.md#L49) ("thrust can be modeled well by a third-order polynomial in motor voltage"). |
| `THRUST2TORQUE` | 0.00569278844371417 | N·m per N | cf21bl.h L72. Used only by the force/torque mixer ([L102](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/power_distribution_quadrotor.c#L102)). |
| Battery low / critical | 3.35 / 3.0 | V | cf21bl.h L37-38 |
| Hardware (supplementary) | Takeoff weight 34 g with legs and 37 g with guards. Frame 100 mm diagonal, motor centre to motor centre (so 50 mm arm). 4 × 08028-10000KV motors "generating up to 30 grams thrust each". 55 mm propellers with 35 mm pitch. 350 mAh LiPo. Kit has CCW and CW 55-35 propellers. | | Bitcraze CF2.1 Brushless datasheet Rev 3, §5 (Flight specifications), §8 (Mechanical specifications) and §10 (Package contents) |

DERIVED cross-checks: Vm needed for 0.2 N is about 3.126 V, and Vm for `THRUST_MIN` is about 0.781 V. Both come from the real root of the cubic above.

### 1.5 Brushless PID gains compared with CF2

All gains are defined in cf21bl.h L77-156; Q3 and Q4 tabulate them. A diff against [platform_defaults_cf2.h](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/platform/interface/platform_defaults_cf2.h) shows only these PID differences:

- Roll-rate and pitch-rate **KP 200** (CF2: 250).
- Roll-rate and pitch-rate **KI 400** (CF2: 500).
- `PID_VEL_THRUST_BASE` **30000** (CF2: 36000).
- Separately, `ARM_LENGTH` is 0.050 (CF2: 0.046).

Every other PID gain is identical to CF2.

### 1.6 IMU and filter settings (BMI088, cf21bl)

File: [FW/src/hal/src/sensors_bmi088_bmp3xx.c](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/hal/src/sensors_bmi088_bmp3xx.c)

| Item | Value | Lines |
|---|---|---|
| IMU read rate | `SENSORS_READ_RATE_HZ 1000` | L61 |
| Gyro range / scale | ±2000 dps. `DEG_PER_LSB = (2*2000)/65536` | L68-69 |
| Accel range / scale | ±24 g. `G_PER_LSB = (2*24)/65536` | L71-74 |
| Gyro hardware config | `BMI088_GYRO_BW_116_ODR_1000_HZ` (enum name: 116 Hz bandwidth, 1000 Hz ODR) | L411-413 |
| Accel hardware config | `BMI088_ACCEL_BW_OSR4`, `BMI088_ACCEL_ODR_1600_HZ`. The in-code comment at L971 says "145Hz cut-off according to datasheet". I did not check this against the Bosch datasheet, so the 145 Hz figure is UNVERIFIED. | L450-452, L969-982 |
| Software gyro LPF | `GYRO_LPF_CUTOFF_FREQ 80` Hz | L140, init L546 |
| Software accel LPF | `ACCEL_LPF_CUTOFF_FREQ 30` Hz. During prop test the cutoff is 500 Hz (L966). | L141, init L547 |
| LPF type | `lpf2p`: second-order Butterworth biquad (bilinear transform with `cos(pi/4)` damping), sample rate 1000 Hz | [filter.c L65-101](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/utils/src/filter.c#L65-L101) |
| Controller filters | Attitude and rate D-filters off. Position and velocity D-filters on at 20 Hz. See 1.3. | platform_defaults.h L97-145 |

---

## Q2. PID controller structure and loop rates

File: [FW/src/modules/src/controller/controller_pid.c](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/controller_pid.c). The rate macros are in [stabilizer_types.h L364-377](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/interface/stabilizer_types.h#L364-L377).

```c
#define RATE_MAIN_LOOP RATE_1000_HZ
#define ATTITUDE_RATE RATE_500_HZ
#define POSITION_RATE RATE_100_HZ
#define RATE_HL_COMMANDER RATE_100_HZ
#define RATE_SUPERVISOR RATE_25_HZ

#define RATE_DO_EXECUTE(RATE_HZ, TICK) ((TICK % (RATE_MAIN_LOOP / RATE_HZ)) == 0)
```

| Loop | Rate | How it is implemented |
|---|---|---|
| Stabilizer main loop | **1000 Hz** | `stabilizerTask` blocks on `sensorsWaitDataReady()`, which is driven by the IMU data-ready interrupt ([stabilizer.c L285-288, L317-322](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/stabilizer.c#L285-L322)). The rate supervisor accepts 997-1003 Hz (L309). `stabilizerStep` starts at 1 (L306) and increments each tick (L382). |
| Attitude PID + rate PID | **500 Hz**, run together in the same call | `if (RATE_DO_EXECUTE(ATTITUDE_RATE, stabilizerStep))` (controller_pid.c L85 and L119). Executes when `tick % 2 == 0`. Both cascaded loops use `dt = 1/500` s (`ATTITUDE_UPDATE_DT`, L13). |
| Position + velocity PID | **100 Hz** | `if (RATE_DO_EXECUTE(POSITION_RATE, stabilizerStep)) positionController(...)` (L115-117). Executes when `tick % 10 == 0`, with `DT = 1/POSITION_RATE` ([position_controller_pid.c L72](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/position_controller_pid.c#L72)). |
| Yaw-setpoint integration | 500 Hz | L85-113 |
| Power distribution, battery compensation, DShot output | **1000 Hz**, every tick | `controller()` is called every tick (stabilizer.c L356). `controlMotors()` and `motorsBurstDshot()` run every tick (L360-364). Between 500 Hz updates the roll/pitch/yaw commands hold their last value. |
| HL commander setpoint | 100 Hz | `crtpCommanderHighLevelGetSetpoint` returns false unless `RATE_DO_EXECUTE(RATE_HL_COMMANDER, ...)` ([crtp_commander_high_level.c L345-349](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/crtp_commander_high_level.c#L345-L349)) |

**Order within one tick** (controller_pid.c L79-179):

1. `control->controlMode = controlModeLegacy` (L79).
2. If `setpoint->mode` changed since the previous call (memcmp), the controller resets all position and attitude PIDs and filters (L66-72, L81-83).
3. At 500 Hz, the yaw setpoint is updated (L85-113):
   - `modeVelocity`: `yaw_des = capAngle(yaw_des + yawrate_sp * 1/500)`.
   - `modeAbs`: `yaw_des = setpoint->attitude.yaw`.
   - If quaternion mode: yaw is taken from the setpoint quaternion.
4. At 100 Hz: `positionController(&actuatorThrust, &attitudeDesired, setpoint, state)` (L115-117).
5. At 500 Hz (L119-159):
   - If `mode.z == modeDisable`, then `actuatorThrust = setpoint->thrust`.
   - If `mode.x` or `mode.y` is `modeDisable`, then roll and pitch come from `setpoint->attitude`.
   - The attitude PID runs, producing desired rates. If `mode.roll` or `mode.pitch` is `modeVelocity`, the rate setpoint overrides the desired rate.
   - The rate PID runs on `(gyro.x, -gyro.y, gyro.z)`.
   - `control->yaw = -control->yaw`.
6. Every tick: `control->thrust = actuatorThrust`. If the thrust is 0, all commands are zeroed and the PIDs are reset (L161-179).

The PID controller applies **no tilt compensation** to the thrust. The log comment for `actuatorThrust` reads "Thrust command without (tilt)compensation" (L219-222), and no compensation is applied in the code.

**How the setpoint mode selects position or velocity control.** The per-axis `stab_mode_t` is one of `modeDisable=0`, `modeAbs`, `modeVelocity` ([stabilizer_types.h L245-259](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/interface/stabilizer_types.h#L245-L259)). The position controller then branches as follows ([position_controller_pid.c L215-231](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/position_controller_pid.c#L215-L231)):

- `mode.x/y == modeAbs`: the position PID output replaces the velocity setpoint.
- Otherwise, if `!setpoint->velocity_body`: the world-frame `setpoint->velocity` is rotated by yaw into the body-yaw frame.
- Otherwise: the velocity is used as given, in the body frame.
- `mode.z == modeAbs`: the z position PID output replaces `velocity.z`. Otherwise `setpoint->velocity.z` is used directly.

Examples of what sets each mode:

| Command | Modes set | Source |
|---|---|---|
| Generic position packet | x/y/z `modeAbs`, yaw `modeAbs` | [crtp_commander_generic.c L506-522](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/crtp_commander_generic.c#L506-L522) |
| velocityWorld | x/y/z `modeVelocity`, yaw `modeVelocity` | L143-160 |
| hover | x/y `modeVelocity` with `velocity_body = true`, z `modeAbs` | L405-424 |
| HL commander | x/y/z `modeAbs`, yaw `modeAbs`, roll/pitch/quat disabled | see Q8 |

**Setpoint units** ([stabilizer_types.h L261-275](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/interface/stabilizer_types.h#L261-L275)):

- `attitude` in deg and `attitudeRate` in deg/s.
- `position` in m and `velocity` in m/s.
- `acceleration` in m/s² and `jerk` in m/s³.
- `thrust` is a float in PWM-like units.

---

## Q3. Position and velocity controller (`position_controller_pid.c`)

File: [FW/src/modules/src/controller/position_controller_pid.c](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/position_controller_pid.c). Gains come from cf21bl.h (the values are linked in each row).

### 3.1 Gains (default; all are runtime params in groups `posCtlPid` and `velCtlPid`, L462-603)

| PID | kp | ki | kd | kff | Input → output units | cf21bl.h lines |
|---|---|---|---|---|---|---|
| posX | 2.0 | 0.0 | 0.0 | 0.0 | m → m/s (body-yaw frame) | [L139-142](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/platform/interface/platform_defaults_cf21bl.h#L139-L142) |
| posY | 2.0 | 0.0 | 0.0 | 0.0 | m → m/s (body-yaw frame) | [L144-147](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/platform/interface/platform_defaults_cf21bl.h#L144-L147) |
| posZ | 2.0 | 0.5 | 0.0 | 0.0 | m → m/s (world z) | [L149-152](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/platform/interface/platform_defaults_cf21bl.h#L149-L152) |
| velX | 25.0 | 1.0 | 0.0 | 0.0 | m/s → deg (pitch, see sign below) | [L113-116](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/platform/interface/platform_defaults_cf21bl.h#L113-L116) |
| velY | 25.0 | 1.0 | 0.0 | 0.0 | m/s → deg (roll) | [L118-121](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/platform/interface/platform_defaults_cf21bl.h#L118-L121) |
| velZ | 25.0 | 15.0 | 0.0 | 0.0 | m/s → "thrustRaw" (×1000 gives PWM units) | [L123-126](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/platform/interface/platform_defaults_cf21bl.h#L123-L126) |

The `_BARO_Z_HOLD` velZ gains (3.0, 1.0, 1.5, 0) and thrustBase 38000 apply only with `CONFIG_CONTROLLER_PID_IMPROVED_BARO_Z_HOLD`, which is off by default (L107-127, L157-161).

All six PIDs run at 100 Hz with `dt = 0.01 s` (L72, L95-155, init L166-181).

### 3.2 Integral limits

The position controller never calls `pidSetIntegralLimit`. Every pos/vel PID therefore keeps the `pidInit` default:

- `iLimit = DEFAULT_PID_INTEGRATION_LIMIT = 5000.0`, in units of error·s ([pid.h L33](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/utils/interface/pid.h#L33-L34), [pid.c L48](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/utils/src/pid.c#L48)).
- The integrator is clamped as `integ = constrain(integ, -iLimit, iLimit)` ([pid.c L108-114](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/utils/src/pid.c#L108-L114)). In practice this limit is effectively inactive. The output limits below are what bound the outputs.

### 3.3 Output limits and constants

| Name | Value | Units | Source |
|---|---|---|---|
| `rLimit` = `PID_VEL_ROLL_MAX` | 20.0 | deg | L61 with cf21bl.h L133 |
| `pLimit` = `PID_VEL_PITCH_MAX` | 20.0 | deg | L62 with cf21bl.h L134 |
| `rpLimitOverhead` | 1.10 | - | L63 |
| `xVelMax`, `yVelMax`, `zVelMax` | 1.0, 1.0, 1.0 | m/s | L65-67 with cf21bl.h L154-156 |
| `velMaxOverhead` | 1.10 | - | L68 |
| posX/posY `outputLimit` | `xVelMax*1.1` = 1.1 | m/s | L196-197 |
| posZ `outputLimit` | `fmaxf(zVelMax, 0.5f)*1.1` = 1.1 | m/s | L198-200 |
| velX `outputLimit` / velY `outputLimit` | `pLimit*1.1` = 22 / `rLimit*1.1` = 22 | deg. The result is then clamped to ±20 deg (L254-255). | L239-240 |
| velZ `outputLimit` | `UINT16_MAX / 2 / thrustScale` = 32767/1000 = **32.767** (DERIVED, integer division first) | thrustRaw units | L242 |
| `thrustScale` | 1000.0 | PWM units per thrustRaw unit | L70 |
| `thrustBase` (Brushless) | **30000** (CF2: 36000) | PWM units, 0-65535 | L160 with cf21bl.h L135 |
| `thrustMin` | 20000 | PWM units | L162 with cf21bl.h L137 |
| Final thrust clamp | [0, 65535] | PWM units | L266 |

### 3.4 Position and velocity "LPF" flags

| Flag / cutoff | Value | Source |
|---|---|---|
| `posFiltEnable` / `posFiltCutoff` (x, y) | true / 20 Hz | L73, L75 with platform_defaults.h L122-127 |
| `posZFiltEnable` / `posZFiltCutoff` | true / 20 Hz | L77, L79 with platform_defaults.h L128-133 |
| `velFiltEnable` / `velFiltCutoff` (x, y) | true / 20 Hz | L74, L76 with platform_defaults.h L134-139 |
| `velZFiltEnable` / `velZFiltCutoff` | true / 20 Hz | L78, L83 with platform_defaults.h L140-145 |

These flags are passed to `pidInit(..., samplingRate=POSITION_RATE (100 Hz), cutoffFreq, enableDFilter)` (L168-180).

The filter acts **only on the D term**: `pid->deriv = lpf2pApply(&pid->dFilter, delta / pid->dt)` ([pid.c L93-101](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/utils/src/pid.c#L93-L101)). The exception is `CONFIG_CONTROLLER_PID_FILTER_ALL`, which filters the whole output (L122-134) but is off by default. All pos/vel `kd` are 0, so **these filters have no effect on the default outputs** (DERIVED from the code).

### 3.5 The generic PID (`pidUpdate`)

From [pid.c L58-145](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/utils/src/pid.c#L58-L145):

```c
pid->error = pid->desired - measured;
pid->outP = pid->kp * pid->error;
float delta = -(measured - pid->prevMeasured);      // D on measurement (no derivative kick)
pid->deriv = lpf2pApply(&pid->dFilter, delta / pid->dt);  // or unfiltered if enableDFilter false
pid->outD = pid->kd * pid->deriv;
pid->integ += pid->error * pid->dt;
pid->integ = constrain(pid->integ, -pid->iLimit, pid->iLimit);  // if iLimit != 0
pid->outI = pid->ki * pid->integ;
pid->outFF = pid->kff * pid->desired;
output = constrain(output, -pid->outputLimit, pid->outputLimit); // if outputLimit != 0
```

In words: output = kp·e + kd·d(-y)/dt + ki·∫e dt + kff·r. The integration is explicit Euler, and the error is clamped to ±180 deg only when `isYawAngle` is set.

### 3.6 Exact equations

**(a) Is the velocity setpoint added as feedforward in absolute-position mode? No, not in 2026.08.** In `modeAbs` the velocity setpoint is **overwritten** by the position-PID output. `setpoint->velocity` is discarded for that axis ([L211-231](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/position_controller_pid.c#L211-L231)):

```c
  float globalvx = setpoint->velocity.x;
  float globalvy = setpoint->velocity.y;

  //X, Y
  Axis3f setpoint_velocity;
  setpoint_velocity.x = setpoint->velocity.x;
  setpoint_velocity.y = setpoint->velocity.y;
  setpoint_velocity.z = setpoint->velocity.z;
  if (setpoint->mode.x == modeAbs) {
    setpoint_velocity.x = runPid(state_body_x, &this.pidX, setp_body_x, DT);
  } else if (!setpoint->velocity_body) {
    setpoint_velocity.x = globalvx * cosyaw + globalvy * sinyaw;
  }
  if (setpoint->mode.y == modeAbs) {
    setpoint_velocity.y = runPid(state_body_y, &this.pidY, setp_body_y, DT);
  } else if (!setpoint->velocity_body) {
    setpoint_velocity.y = globalvy * cosyaw - globalvx * sinyaw;
  }
  if (setpoint->mode.z == modeAbs) {
    setpoint_velocity.z = runPid(state->position.z, &this.pidZ, setpoint->position.z, DT);
  }
```

The only feedforward path is the generic `outFF = kff * desired`:

- For the position PIDs, `desired` is the position setpoint.
- For the velocity PIDs, `desired` is the velocity setpoint. A nonzero `vxKFF` would therefore act as a velocity-setpoint feedforward into pitch.

All `kff` default to 0 (cf21bl.h L116, L121, L126, L142, L147, L152).

**(b) Yaw rotation into the body-yaw frame** ([L202-209](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/position_controller_pid.c#L202-L209) and [L245-248](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/position_controller_pid.c#L245-L248)). The rotation uses yaw only, with ψ = `state->attitude.yaw` in degrees. z is not rotated.

```c
  float cosyaw = cosf(state->attitude.yaw * (float)M_PI / 180.0f);
  float sinyaw = sinf(state->attitude.yaw * (float)M_PI / 180.0f);
  float setp_body_x = setpoint->position.x * cosyaw + setpoint->position.y * sinyaw;
  float setp_body_y = -setpoint->position.x * sinyaw + setpoint->position.y * cosyaw;
  state_body_x = state->position.x * cosyaw + state->position.y * sinyaw;
  state_body_y = -state->position.x * sinyaw + state->position.y * cosyaw;
  ...
  state_body_vx = state->velocity.x * cosyaw + state->velocity.y * sinyaw;
  state_body_vy = -state->velocity.x * sinyaw + state->velocity.y * cosyaw;
```

**(c) Velocity-PID outputs to roll and pitch commands** ([L250-255](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/position_controller_pid.c#L250-L255)):

```c
  // Roll and Pitch
  attitude->pitch = -runPid(state_body_vx, &this.pidVX, setpoint_velocity->x, DT);
  attitude->roll = -runPid(state_body_vy, &this.pidVY, setpoint_velocity->y, DT);

  attitude->roll  = constrain(attitude->roll,  -rLimit, rLimit);
  attitude->pitch = constrain(attitude->pitch, -pLimit, pLimit);
```

The signs are consistent (DERIVED from the code plus the frame definitions):

- **Pitch** is in the legacy convention, where positive means nose up (stabilizer_types.h L178). A positive x-velocity error gives a positive PID output, so pitch becomes negative (nose down) and the vehicle accelerates toward +x.
- **Roll** is positive when the right side drops (Bitcraze coordinate page). A positive y-velocity error (toward the left) gives a negative roll, which drops the left side and accelerates toward +y.
- The outputs are in degrees and go to the 500 Hz attitude PID.

**(d) Thrust** ([L257-266](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/position_controller_pid.c#L257-L266)):

```c
  // Thrust
  float thrustRaw = runPid(state->velocity.z, &this.pidVZ, setpoint_velocity->z, DT);
  // Scale the thrust and add feed forward term
  *thrust = thrustRaw*thrustScale + this.thrustBase;
  // Check for minimum thrust
  if (*thrust < this.thrustMin) {
    *thrust = this.thrustMin;
  }
    // saturate
  *thrust = constrain(*thrust, 0, UINT16_MAX);
```

So `thrust = clamp(max(1000·PID_vz(vz_sp − vz) + 30000, 20000), 0, 65535)`, and `|PID_vz| ≤ 32.767`. Here vz is `state->velocity.z`, the world-frame value.

**(e) Is acceleration feedforward used? No.** `controller_pid.c`, `position_controller_pid.c` and `attitude_pid_controller.c` contain no reference to `setpoint->acceleration` or `jerk` (grep, 2026.08).

DERIVED sanity check: `thrustBase` 30000 maps to 30000/65535 × 0.2 N = 0.0916 N per motor, or 0.366 N total (37.3 g-equivalent). `CF_MASS` 39.3 g needs about 0.0964 N per motor, a command of about 31582. The z-velocity integrator supplies the difference.

---

## Q4. Attitude and rate PIDs (`attitude_pid_controller.c`)

File: [FW/src/modules/src/controller/attitude_pid_controller.c](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/attitude_pid_controller.c). The gain objects are at L57-97 and init at L105-134. Gains come from cf21bl.h L77-111.

| PID | kp | ki | kd | kff | Integral limit (`pidSetIntegralLimit`) | Input → output |
|---|---|---|---|---|---|---|
| Roll rate | **200** | **400** | 2.5 | 0 | 33.3 | deg/s → int16 command |
| Pitch rate | **200** | **400** | 2.5 | 0 | 33.3 | deg/s → int16 command |
| Yaw rate | 120 | 16.7 | 0 | 0 | 166.7 | deg/s → int16 command |
| Roll (attitude) | 6 | 3 | 0 | 0 | 20 | deg → deg/s |
| Pitch (attitude) | 6 | 3 | 0 | 0 | 20 | deg → deg/s |
| Yaw (attitude) | 6 | 1 | 0.35 | 0 | 360 | deg → deg/s |

Sources: the gain values are at [cf21bl.h L77-111](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/platform/interface/platform_defaults_cf21bl.h#L77-L111). The integral limits are applied at [attitude_pid_controller.c L118-120 and L129-131](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/attitude_pid_controller.c#L118-L131). The limits are on `integ`, so they are in deg·s or (deg/s)·s.

- **dt** = 1/500 s for all six PIDs (`updateDt` = `ATTITUDE_UPDATE_DT`; controller_pid.c L13, L30).
- **Output limits.** The attitude and rate PIDs have `outputLimit = 0`, meaning no limit (pid.c L49, L136-140). Each rate-PID output is saturated by `saturateSignedInt16` to ±32767 (L46-55, L146-153).
- **D-term filters.**
  - Attitude: `attFiltEnable = ATTITUDE_LPF_ENABLE = false`, with cutoff 15 Hz if enabled (L38, L40).
  - Rate: `rateFiltEnable = ATTITUDE_RATE_LPF_ENABLE = false`, with cutoffs `omx/omy/omzFiltCut` = 30 Hz if enabled (L39, L41-43).
  - So by default the rate D-term (kd = 2.5) is the **raw** finite difference of the measured gyro, which is already 80 Hz-filtered by the sensor driver. It uses D-on-measurement (pid.c L82). There is no output LPF.
  - Runtime params: `pid_attitude.attFiltEn/attFiltCut` and `pid_rate.rateFiltEn/omxFiltCut/...` (L374-378, L437-449).
- **Inputs** ([controller_pid.c L129-143](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/controller/controller_pid.c#L129-L143)):
  - The attitude loop uses `state->attitude.{roll,pitch,yaw}` in degrees, with legacy pitch (positive = nose up).
  - The rate loop uses `sensors->gyro.x, -sensors->gyro.y, sensors->gyro.z` in deg/s. Pitch rate is negated to match the legacy pitch sign.
- **Yaw handling.**
  - The yaw attitude PID uses `isYawAngle = true`, which wraps the error and the D delta into ±180 deg (L170; pid.c L64-70, L85-91).
  - The yaw setpoint is wrapped with `capAngle` (controller_pid.c L52-64, L112).
  - In `modeVelocity` the yaw setpoint integrates the commanded yaw rate (L87-88). `yawMaxDelta` = 0, so the yaw setpoint is unbounded relative to the current yaw (L90-103; platform_defaults.h L118-120).
  - The yaw command is negated before mixing: `control->yaw = -control->yaw;` (controller_pid.c L149).
- **Roll/pitch rate-mode override.** If `mode.roll/pitch == modeVelocity`, the rate setpoint replaces the attitude-PID output (L133-139).
- **Output units.** `control->roll/pitch/yaw` are `int16_t` in the legacy "PWM-like" units, and `control->thrust` is a float ([stabilizer_types.h L187-201](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/interface/stabilizer_types.h#L187-L201): "legacy mode with int16_t roll, pitch, yaw and float thrust").

---

## Q5. Power distribution, mixer and motor command path

File: [FW/src/modules/src/power_distribution_quadrotor.c](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/power_distribution_quadrotor.c)

### 5.1 Control mode

The PID controller sets `controlModeLegacy` (controller_pid.c L79). The control signal is int16 roll/pitch/yaw plus a float thrust in PWM-like 0-65535 units. **It is not force/torque mode.**

### 5.2 Legacy mixer (used by PID) — exact code

[L84-93](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/power_distribution_quadrotor.c#L84-L93):

```c
static void powerDistributionLegacy(const control_t *control, motors_thrust_uncapped_t* motorThrustUncapped)
{
  int16_t r = control->roll / 2.0f;
  int16_t p = control->pitch / 2.0f;

  motorThrustUncapped->motors.m1 = control->thrust - r + p + control->yaw;
  motorThrustUncapped->motors.m2 = control->thrust - r - p - control->yaw;
  motorThrustUncapped->motors.m3 = control->thrust + r - p + control->yaw;
  motorThrustUncapped->motors.m4 = control->thrust + r + p - control->yaw;
}
```

Substitute `control->yaw = -u_yaw`, where `u_yaw`, `u_roll` and `u_pitch` are the rate-PID int16 outputs and pitch is legacy (positive = nose up). The mixer becomes (DERIVED):

```
m1 = T - u_roll/2 + u_pitch/2 - u_yaw
m2 = T - u_roll/2 - u_pitch/2 + u_yaw
m3 = T + u_roll/2 - u_pitch/2 - u_yaw
m4 = T + u_roll/2 + u_pitch/2 + u_yaw
```

The `/2` results are truncated to `int16_t`, and the sums are stored as `int32` (`motors_thrust_uncapped_t`, [stabilizer_types.h L225-233](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/interface/stabilizer_types.h#L225-L233)).

**Arm/geometry factor.** The legacy mixer uses **no arm length**. Its only factor is the `/2` on roll and pitch. `ARM_LENGTH` appears only in the force/torque mixer, which the PID controller does not use ([L95-117](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/power_distribution_quadrotor.c#L95-L117)). It is quoted here because its signs define the geometry:

```c
  const float arm = 0.707106781f * ARM_LENGTH;
  const float rollPart = 0.25f / arm * control->torqueX;
  const float pitchPart = 0.25f / arm * control->torqueY;
  const float thrustPart = 0.25f * control->thrustSi; // N (per rotor)
  const float yawPart = 0.25f * control->torqueZ / THRUST2TORQUE;

  motorForces[0] = thrustPart - rollPart - pitchPart - yawPart;
  motorForces[1] = thrustPart - rollPart + pitchPart + yawPart;
  motorForces[2] = thrustPart + rollPart + pitchPart - yawPart;
  motorForces[3] = thrustPart + rollPart - pitchPart + yawPart;
  ...
  motorThrustUncapped->list[motorIndex] = motorForce / THRUST_MAX * UINT16_MAX;
```

### 5.3 Motor layout (body frame x forward, y left, z up)

| Motor | Position (x, y) [m] | Spin seen from above |
|---|---|---|
| M1 (index 0) | front-right (+0.03536, −0.03536) | CCW |
| M2 (index 1) | rear-right (−0.03536, −0.03536) | CW |
| M3 (index 2) | rear-left (−0.03536, +0.03536) | CCW |
| M4 (index 3) | front-left (+0.03536, +0.03536) | CW |

The 0.03536 m offsets are DERIVED from `ARM_LENGTH` 0.050 m at 45°. They also appear literally in crazyflow `cf21B_500.xml` L72-75.

Evidence for this layout:

1. **Positions from the firmware force/torque mixer** (DERIVED; signs above, in the x-fwd/y-left/z-up frame):
   - Positive `torqueX` (right side down) lowers m1 and m2 and raises m3 and m4. So M1 and M2 are on the right (y < 0).
   - Positive `torqueY` (nose down; a thrust F at +x gives τ_y = −xF) lowers m1 and m4. So M1 and M4 are at the front.
   - The legacy mixer agrees. A positive legacy pitch command (nose up) raises m1 and m4 (front). A positive roll command raises m3 and m4 (left side), which drops the right side.
2. **Spin directions** (DERIVED; the firmware never states them in text). Positive `torqueZ` (CCW yaw) raises m2 and m4 (`+yawPart`). A rotor spinning CW puts a CCW (+z) reaction torque on the body, so M2 and M4 spin CW and M1 and M3 spin CCW.
3. **Paper agrees.** Eq. (8) gives `L = [[-ℓ/2, -ℓ/2, ℓ/2, ℓ/2], [-ℓ/2, ℓ/2, ℓ/2, -ℓ/2]]`, and the yaw row of Eq. (7) is `[-1, 1, -1, 1]`.
4. **crazyflow agrees.** `mixing_matrix = [[-1,-1,1,1],[-1,1,1,-1],[-1,1,-1,1]]`, and the XML motor sites are motor0 at (0.03536, −0.03536), motor1 at (−,−), motor2 at (−,+) and motor3 at (+,+) (see Q10).

**UNVERIFIED:** I found no Bitcraze document that explicitly labels the Brushless motor numbers with CW/CCW. The spin directions above rest on the consistent mixer signs from three sources.

### 5.4 From thrust command to the motor (Brushless, default build)

The pipeline runs at **1 kHz**. `controlMotors()` is at [stabilizer.c L255-261](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/stabilizer.c#L255-L261):

```c
static void controlMotors(const control_t* control) {
  powerDistribution(control, &motorThrustUncapped);
  batteryCompensation(&motorThrustUncapped, &motorThrustBatCompUncapped);
  const bool isCapped = powerDistributionCap(&motorThrustBatCompUncapped, &motorPwm);
  logCapWarning(isCapped);
  setMotorRatios(&motorPwm);
}
```

**Step 1: battery compensation** ([stabilizer.c L208-219](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/stabilizer.c#L208-L219) and [motors.c L180-222](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/src/motors.c#L180-L222)).

```c
  float b = 0.01f; // 0.2f = Convergence (95%) in ~10 steps = ~20ms
  static float supplyVoltage = 4.2;
  supplyVoltage = supplyVoltage + b*(pmGetBatteryVoltage() - supplyVoltage);
```

At 1 kHz this first-order filter has τ ≈ 0.0995 s (DERIVED). Note that the code comment refers to b = 0.2, not to the b = 0.01 actually used.

```c
  if (supplyVoltage < 2.0f) { return 0.0f; }
  float thrust = (iThrust / 65535.0f) * THRUST_MAX; // rescaling integer thrust to N
  if (thrust < THRUST_MIN) { return 0.0f; }          // Make sure inversion is unique
  ...
    static const float p = -VMOTOR2THRUST2 / (3 * VMOTOR2THRUST3);
    float q = p * p * p + (VMOTOR2THRUST2 * VMOTOR2THRUST1 - 3 * VMOTOR2THRUST3 * (VMOTOR2THRUST0 - thrust)) / (6 * VMOTOR2THRUST3 * VMOTOR2THRUST3);
    static const float r = VMOTOR2THRUST1 / (3 * VMOTOR2THRUST3);
    float qrp = sqrtf(q * q + (r - p * p) * (r - p * p) * (r - p * p));
    float motorVoltage = cbrtf(q + qrp) + cbrtf(q - qrp) + p;
    float ratio = motorVoltage / supplyVoltage;
    return UINT16_MAX * ratio;
```

What this means for the simulator:

- **Commanded thrust per motor:** T_i = m_i/65535 × 0.2 N, where m_i is the pre-compensation mixer output. The `THRUST_MAX` = 0.2 N per motor scaling *is* the 200 mN cap.
- **Duty ratio:** the firmware solves thrust(Vm) = T_i for Vm and outputs duty = 65535·Vm/V_bat,filt.
- **Low commands:** if T_i < `THRUST_MIN`, the output is 0 before the idle clamp.
- The comment "Ithrust is thrust mapped for 65536 <==> max thrust" is at [motors.c L701](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/src/motors.c#L701).

**Step 2: cap and idle** ([power_distribution_quadrotor.c L160-199](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/power_distribution_quadrotor.c#L160-L199)). If the largest compensated value exceeds 65535, all four motors are reduced by the **same** amount (`reduction = highest - 65535`). Then `capMinThrust(x, idleThrust)` raises each value to at least `idleThrust`:

```c
  int32_t reduction = 0;
  if (highestThrustFound > maxAllowedThrust)
  {
    reduction = highestThrustFound - maxAllowedThrust;
    isCapped = true;
  }
  for (int motorIndex = 0; motorIndex < STABILIZER_NR_OF_MOTORS; motorIndex++)
  {
    int32_t thrustCappedUpper = motorThrustBatCompUncapped->list[motorIndex] - reduction;
    motorPwm->list[motorIndex] = capMinThrust(thrustCappedUpper, powerDistributionGetIdleThrust());
  }
```

- `idleThrust` = `CONFIG_MOTORS_DEFAULT_IDLE_THRUST` = 7000 when arming is required (L43-49, L192-199). It is also a runtime param, `powerDist.idleThrust` (L216).
- `idleThrust` is applied **after** compensation, so it is a duty ratio (7000/65535 of V_bat), not a thrust value.
- `powerDistributionGetMaxThrust()` = 4 × `THRUST_MAX` = 0.8 N (L201-203).

**Step 3: `motorsSetRatio`, then DShot** ([motors.c L702-746](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/src/motors.c#L702-L746) and [L601-651](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/src/motors.c#L601-L651)). `motor_ratios[id] = ratio` (uint16, logged as `motor.m1..m4`). Then:

```c
  // Scale 16 -> 11 bits
  dshotRatio = (ratio >> 5);
  // Remove command area of DSHOT
  if (dshotRatio < (DSHOT_MIN_THROTTLE - 1))
  {
    dshotRatio = 0;
  }
  dshotBits = (dshotRatio << 1) | (dshot_telemetry ? 1 : 0);
```

- **DShot throttle** = ratio >> 5, which is 0..2047. Values below 47 become 0.
- `DSHOT_MIN_THROTTLE` = 48 and `DSHOT_MAX_THROTTLE` = 2047 ([motors.h L121-125](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/interface/motors.h#L121-L125)).
- Idle 7000 maps to DShot 218, and 65535 maps to 2047 (DERIVED).
- The 4-bit checksum is inverted for bidirectional DShot (L637-639).
- All four frames are fired by `motorsBurstDshot()` once per stabilizer tick (stabilizer.c L362-364).
- When motors are not allowed to run, `motorsStop()` sets ratio 0 and still bursts DShot (motors.c L378-391).

**UNVERIFIED:** how the ESC firmware (BLHeli_S/Bluejay, per the datasheet) maps a DShot throttle value to motor voltage or duty. Battery compensation assumes Vm = (ratio/65535)·V_bat (battery_compensation.md L60-64), but that ESC-side mapping is not in this repo.

**Logging along this path:**

| Log variable | What it holds | Source |
|---|---|---|
| `motor.m1req..m4req` (int32) | Post-compensation, pre-cap values | [stabilizer.c L891-916](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/stabilizer.c#L891-L916) |
| `motor.m1..m4` (uint16) | Final ratios | [motors.c L1061-1077](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/src/motors.c#L1061-L1077) |

---

## Q6. Motor RPM logging (`motor.m1_rpm` .. `m4_rpm`)

| Item | Value | Source |
|---|---|---|
| Log variables | `LOG_UINT16 m1_rpm..m4_rpm` → `motorRPMs[]`, in group `motor`. Compiled only with `CONFIG_MOTORS_ESC_PROTOCOL_DSHOT_BIDIRECTIONAL`, which is on by default for cf21bl. The doc string reads "UINT16_MAX is invalid or no value". | [motors.c L1079-1096](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/src/motors.c#L1079-L1096) |
| Initial / invalid value | 65535 (`DSHOT_RPM_INVALID`) | motors.c L71, L90-92 |
| Where updated | In the DMA transfer-complete IRQ, after receiving the ESC's bidirectional-DShot telemetry reply: `motorRPMs[id] = dshotDecodeTelemetryRPM(dshotTelemetryPackets[id]);` | [motors.c L915-927](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/src/motors.c#L915-L927) |
| How often | One telemetry exchange per `motorsBurstDshot()`, which is called once per 1 kHz stabilizer tick, whether the motors are running or stopped. So **about 1 kHz per motor** (DERIVED from stabilizer.c L360-367 and motors.c L378-391). M2 is started later because it shares a DMA request with M4 (motors.c L653-657). | stabilizer.c / motors.c |
| Formula | `period = (valueGCR & 0x01ff) << ((valueGCR & 0xfe00) >> 9);` then `rpm = (uint16_t)((1000000UL * 60 * 2 / period) / (motorNbrOfPoles));` `0x0fff` decodes to 0 rpm, and period 0 is invalid. | [motors.c L572-591](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/drivers/src/motors.c#L572-L591) |
| Poles | `motorNbrOfPoles = CONFIG_MOTORS_NBR_OF_POLES` = **12** | motors.c L84, Kconfig L213-217 |

The unit is mechanical **RPM**, computed as eRPM / (poles/2) = eRPM / 6. With 12 poles, rpm = 10⁷ / period[µs] (DERIVED).

How often the *host* receives the value depends on the log-block period set by the client. That is outside the firmware and not specified here.

---

## Q7. IMU logging (`acc.*`, `gyro.*`)

| Item | Value | Source |
|---|---|---|
| `acc.x/y/z` | `LOG_FLOAT` of `sensorData.acc`. Units are **Gs** ("Acceleration in X [Gs]"). The group doc says "based on body frame. Compensated for a miss-alignment by gravity at startup." | [stabilizer.c L608-633](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/stabilizer.c#L608-L633). `sensorData_t.acc` is commented "Gs" at [stabilizer_types.h L166](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/interface/stabilizer_types.h#L166). |
| `gyro.x/y/z` | deg/s, "after filtering" | [stabilizer.c L677-693](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/stabilizer.c#L677-L693), stabilizer_types.h L167 |
| Body axes | x forward, y left, z up. `IMU_PHI/THETA/PSI` = 0, so the airframe alignment is identity. The gravity trim uses config-block roll/pitch calibration. | sensors_bmi088_bmp3xx.c L150-152, L898-923, L930-948, L550-553; Bitcraze coordinate page |
| Acc chain | raw × `G_PER_LSB` / `accScale`, then `sensorsAlignToAirframe`, then `sensorsAccAlignToGravity`, then the 30 Hz lpf2p | [sensors_bmi088_bmp3xx.c L336-342](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/hal/src/sensors_bmi088_bmp3xx.c#L336-L342) |
| Gyro chain | (raw − bias) × `DEG_PER_LSB`, then align, then the 80 Hz lpf2p | [L325-330](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/hal/src/sensors_bmi088_bmp3xx.c#L325-L330) |
| Filters before logging | Hardware: accel OSR4 at ODR 1600 Hz (comment says 145 Hz, UNVERIFIED); gyro BW 116 Hz at ODR 1000 Hz. Software: **second-order Butterworth at fs = 1000 Hz, acc 30 Hz, gyro 80 Hz**. The logged values are post-filter. The same filtered data feeds the estimator (L332-346) and the rate controller. | L140-141, L411-413, L450-452, L546-547 |
| Does `acc` include gravity? | **Yes.** It is specific force, and **`acc.z` ≈ +1.0 when level at rest** (see the evidence below). | |
| `state->acc` (different!) | `stateEstimate.ax/ay/az` comes from `state_t.acc`, commented "Gs (but acc.z without considering gravity)". Do not confuse it with `acc.z`. | [stabilizer_types.h L182](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/interface/stabilizer_types.h#L182) |

Evidence that `acc` includes gravity:

- **Scale normalisation.** After the gyro bias is found, `accScale` is set to the mean of |a| over 200 samples, so |acc| = 1.0 at rest by construction ([L676-693](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/hal/src/sensors_bmi088_bmp3xx.c#L676-L693)).
- **Supervisor.** It uses `const float oneG = 1.0f;` and compares `|acc|` against it. The tilt threshold is `acc.z` 0.5, commented "60 degrees tilt (when stationary)" ([supervisor.c L311-327](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/supervisor.c#L311-L327)).
- **Kalman filter.** It converts Gs to m/s² (×9.81, [estimator_kalman.c L382](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/estimator/estimator_kalman.c#L382)) and then subtracts gravity: `zacc ... - GRAVITY_MAGNITUDE * this->R[2][2]` ([kalman_core.c L538-541](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/kalman_core/kalman_core.c#L538-L541)).

---

## Q8. High-level commander `go_to`

| Item | Answer | Source |
|---|---|---|
| Entry points | `go_to()` (legacy packet) always calls `plan_go_to[_from]` with **`linear = false`**. `go_to2()` passes `data->linear`, where the packet field is "set to true for linear interpolation instead of smooth polynomial". | [crtp_commander_high_level.c L641-700](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/crtp_commander_high_level.c#L641-L700), L228 |
| Planner | `plan_go_to_from` calls `piecewise_plan_7th_order_no_jerk` with one piece of length `duration`. It is used for both the smooth and the linear case. | [planner.c L184-223](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/planner.c#L184-L223) |
| Polynomial | **7th order** per axis (x, y, z, yaw), `PP_DEGREE 7`. `poly7_nojerk` matches p, v, a at both ends with **zero jerk at both ends**: poly[3] = 0, and I numerically checked that the jerk at T is 0. | [pptraj.c L148-178, L434-447](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/pptraj.c#L148-L178), [pptraj.h L43-44](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/interface/pptraj.h#L43-L44) |
| Boundary conditions (smooth go_to) | start = current planner evaluation (pos, vel, ω_z, acc); end = (goal, v = 0, ω_z = 0, a = 0). It is rest-to-rest only when starting from rest. From idle/stopped, `go_to` seeds pos/vel/yaw from the last state and uses acc = 0, ω = 0 (static `ev`). Yaw takes the shortest signed angle. | planner.c L186-209, crtp_commander_high_level.c L643-662 |
| Boundary conditions (linear) | start and end velocity = (goal − start)/duration, yaw rate = Δyaw/duration, acc = 0 | planner.c L197-204 |
| Takeoff/land | same 7th-order polynomial, rest-to-rest in z | planner.c L45-58 |
| Setpoint content | position, velocity, acceleration, jerk, yaw (deg), attitudeRate (deg/s, from ω). Modes: x/y/z `modeAbs`, yaw `modeAbs`, roll/pitch/quat `modeDisable`. | [crtp_commander_high_level.c L374-397](https://github.com/bitcraze/crazyflie-firmware/blob/54f31e243a0b28b67efef5ba20dbb6d9890a5478/src/modules/src/crtp_commander_high_level.c#L374-L397) |
| Update rate | **100 Hz** (`RATE_HL_COMMANDER`). The trajectory is evaluated at `t = usecTimestamp()/1e6`. | L345-353 |
| Does the PID use acceleration? | **No.** The PID controller also ignores the HL **velocity**: in `modeAbs` the position-PID output overwrites it (Q3 a). Only position and yaw are used. | position_controller_pid.c L219-231; grep shows no `acceleration` reference in the PID files |

---

## Q9. Paper arXiv:2603.05944v1, "How to Model Your Crazyflie Brushless"

Model (Sec. IV-A, Eqs. 1-8). The state is x ∈ ℝ¹⁷ and the command is u ∈ [0,1]⁴ (unitless).

- p̈ = (1/m)·R(q)e_z·Σ F_thrust(Ω_i) − g e_z, with g = 9.81 m/s². These are Eqs. (1), (2) and (6).
- J ω̇ = τ_m − ω×(Jω). This is Eq. (4).
- Ω̇ = −(1/T)Ω + (K/T)u. This is Eq. (5).

The motor torques are Eq. (7):

```
τ_m = [ L  0 ; 0  [-1 1 -1 1] ] · [ F_thrust(Ω) ; J_m Ω̇ + τ_f(Ω) ]
```

The arm matrix is Eq. (8):

```
L = [[-ℓ/2, -ℓ/2, ℓ/2, ℓ/2], [-ℓ/2, ℓ/2, ℓ/2, -ℓ/2]]
```

Here "ℓ is the width of the quadcopter". The coordinate system is shown in Fig. 1, and "rotations are deemed positive when counter-clockwise" (Sec. IV-A).

| Quantity | Value | Units | Where in paper |
|---|---|---|---|
| Mass m | **44 g** with propeller guards (**40 g** without) | g | Table II |
| Inertia J | **diag(3.3, 3.6, 5.9)·10⁻⁵** with guards (**diag(1.8, 2.4, 3)·10⁻⁵** without) | kg·m² | Table II |
| Width ℓ | **7.07 cm**. The moment arm in L is ℓ/2 = 3.535 cm, so the motor radius is about 5.0 cm (DERIVED). | cm | Table II, Eq. (8) |
| Motor time constant T | **50 ms** (text: T = 0.05 s) | s | Table II, Sec. IV-B |
| Motor amplification K | **2.9·10³** (text: K = 2900) | rad/s | Table II, Sec. IV-B |
| Motor (+prop) inertia J_m | **0.5·10⁻⁷** | kg·m² | Table II |
| Thrust curve | **F_thrust(Ω) = −0.23(Ω/σ)³ + 0.562(Ω/σ)² − 0.043(Ω/σ)**, σ = 2.9·10³ | N; Ω in rad/s ("rad s⁻¹ → N") | Eq. (9); units from Sec. IV-A after Eq. (6) |
| Aero/friction torque | **τ_f(Ω) = 10⁻⁴[−3.4(Ω/σ)³ + 8.7(Ω/σ)² + 2.9(Ω/σ)]** | N·m ("rad s⁻¹ → N m") | Eq. (10), Sec. IV-A after Eq. (7) |
| Yaw torque on body | `[-1, 1, -1, 1]·(J_m Ω̇ + τ_f(Ω))` | N·m | Eq. (7) |
| Motor delay (sim) | Fixed **8 ms** delay. It lumps "the dynamics of the Kalman filter, the sensor low-pass filters and the delay of communication with the motion capture system via Crazyswarm". | s | Sec. IV-C |
| Sim step | 4 ms ("per simulation step (4 ms)") | s | Sec. V-A |
| Aerodynamic drag | **Not identified.** "our model neglects aerodynamics" (Sec. V-B). Aerodynamic forces are noted as challenging to model (Sec. IV-A). | - | Sec. IV-A, V-B |
| Max RPM | Not stated as a number. **DERIVED:** steady state Ω = K·u, so u = 1 gives Ω_max = 2900 rad/s ≈ **27,693 rpm**. Fig. 2's measured range reaches about 2.5·10⁴ rpm (read from the plot). | | Eq. (5), Table II, Fig. 2 |
| Max thrust per motor | Not stated as a number. **DERIVED:** F_thrust(σ) = −0.23 + 0.562 − 0.043 = **0.289 N**. τ_f(σ) = **8.2·10⁻⁴ N·m**. The datasheet's "up to 30 grams thrust each" (0.294 N) is consistent. | N | Eq. (9), (10) |
| Platform claims | "around 50% more thrust" than CF 2.1 (Abstract); "thrust-to-weight ratio of around 3:1" (Sec. I) | | Abstract, Sec. I |
| What u is | Motor commands "which are proportional to the motor voltage" (Sec. III, Software). u ∈ [0,1] (Table I). The exact mapping of u to the firmware's pre- or post-compensation ratio/65535 is **UNVERIFIED** in the paper. | | Sec. III, Table I |
| Battery/voltage dependence | **Not modelled or reported in the paper**: the text never mentions battery level. Supplementary evidence: the paper's code samples `battery_level ∈ [3.0/4.2, 1.0]` and clips u to it, with the comment "The compensation itself is done in the firmware. We only have to account that the maximum thrust is reduced by the battery level." | | CrazyflieBrushJAX `environment/quadcopter.py` [L379](https://github.com/Data-Science-in-Mechanical-Engineering/CrazyflieBrushJAX/blob/5e449f116b03218e803e728f2a9d8f68f60b05fe/environment/quadcopter.py#L379), [L536-541](https://github.com/Data-Science-in-Mechanical-Engineering/CrazyflieBrushJAX/blob/5e449f116b03218e803e728f2a9d8f68f60b05fe/environment/quadcopter.py#L536-L541) |
| Identification method | T and K were fitted from in-flight motor commands and RPM measured with a QRD1114 IR deck. Thrust and torque came from a scale plus rotating-arm testbed, one motor stepped at a time. Inertias and J_m came from manual trajectory fitting. | | Sec. IV-B |
| RL domain randomisation (for reference) | mass ±10 %; inertia and motor dynamics ±20 %; thrust and torque scaling ±20 %; CoG ±1 cm; attitude offsets ±15° | | Sec. VI-A |

The paper's code ([quadcopter.py L26-64](https://github.com/Data-Science-in-Mechanical-Engineering/CrazyflieBrushJAX/blob/5e449f116b03218e803e728f2a9d8f68f60b05fe/environment/quadcopter.py#L26-L64)) uses the same polynomials with unrounded coefficients:

- thrust: −0.23009526, 0.56176458, −0.0433191
- torque: −0.0003396, 0.00087032, 0.0002896
- argument: Ω/2.9e3

Its default `config` at L177 differs from Table II: `mass_body1` 0.0445, `inertia_z` 7.19e-5. Treat Table II as the paper's published value.

---

## Q10. Crazyflow `cf21B_500` parameters (learnsyslab/crazyflow @ c95f69b)

Prefix: `CF = https://github.com/learnsyslab/crazyflow/blob/c95f69bc54f830e859fee4ac5734bf571acd81f3`

**Global** ([crazyflow/dynamics/params.toml L3](https://github.com/learnsyslab/crazyflow/blob/c95f69bc54f830e859fee4ac5734bf571acd81f3/crazyflow/dynamics/params.toml#L3)): `gravity_vec = [0.0, 0.0, -9.81]  # m/s^2`

**First-principles model** ([crazyflow/dynamics/first_principles/params.toml L112-135](https://github.com/learnsyslab/crazyflow/blob/c95f69bc54f830e859fee4ac5734bf571acd81f3/crazyflow/dynamics/first_principles/params.toml#L112-L135)), verbatim:

```toml
[cf21B_500]
mass = 0.0434
J = [
    [25e-6, 0.0,   0.0],
    [0.0,   28e-6, 0.0],
    [0.0,   0.0,   49e-6]
]
thrust_min = 0.02136263065537499  # in N per motor
thrust_max = 0.2  # in N per motor
L = 0.035355
prop_inertia = 38.93e-9
rpm2thrust = [0.0, -3.133427287299859e-7, 4.407354891648379e-10] # TODO , Index is order
rpm2torque = [0.0, 1.65886356219615e-9, 2.4693477924534137e-12] # TODO , Index is order
rotor_dyn_coef = [ 13.996001897562685, 0.00011093207920685363, 5.933168530682111, 0.00031951312393561264,]
mixing_matrix = [
    [-1.0, -1.0,  1.0,  1.0],
    [-1.0,  1.0,  1.0, -1.0],
    [-1.0,  1.0, -1.0,  1.0]
]
drag_matrix = [  # This term is from the so_rpy_rotor_drag dynamics
    [-0.021643637770852733, 0.0, 0.0],
    [0.0, -0.021643637770852733, 0.0],
    [0.0, 0.0, -0.02477138502714662]
]
```

Field semantics, from the file header (L3-29) and [first_principles/dynamics.py L62-175](https://github.com/learnsyslab/crazyflow/blob/c95f69bc54f830e859fee4ac5734bf571acd81f3/crazyflow/dynamics/first_principles/dynamics.py#L62-L175):

- **Command and state units.** The command is four motor speeds in **RPM**, and `rotor_vel` is also in RPM.
- **Thrust and torque.** Per motor, `thrust = k0 + k1·rpm + k2·rpm²` [N] and `torque = c0 + c1·rpm + c2·rpm²` [N·m]. Coefficient units: k1 is N/rpm, k2 is N/rpm² (and similarly for c1, c2), DERIVED from the formula.
- **Lever arm.** `L` [m] is the "distance of the motors to the body axes". The roll/pitch torque is `mixing_matrix @ (thrust·L)` (rows 0-1).
- **Yaw torque.** It is `mixing_matrix[2] · torque_motor`.
- **Gyroscopic and spin-up terms.** `prop_inertia` [kg·m²] gives the gyroscopic term (ω_y·H, −ω_x·H) and the spin-up reaction on z. Here H = Σ mixing[2]_i · prop_inertia · ω_rotor,i, in rad/s.
- **Rotor dynamics.** `rotor_vel_dot = a·(cmd−ω) + b·(cmd²−ω²)` when cmd > ω, and `c·(cmd−ω) + d·(cmd²−ω²)` otherwise. Here [a, b, c, d] = `rotor_dyn_coef`, with a and c in 1/s and b and d in 1/(rpm·s) (DERIVED from the dimensions).
- **Drag.** It is computed in the body frame as `F_drag = Rᵀ·D·R·v`, with D in N/(m/s).
- **Thrust limits.** `thrust_min/max` are "used by the simulator but not by the dynamics function" ([docs parametrize.md L137](https://github.com/learnsyslab/crazyflow/blob/c95f69bc54f830e859fee4ac5734bf571acd81f3/docs/user-guide/dynamics/parametrize.md#L137)).

**Fitted models**: `so_rpy`, `so_rpy_rotor` and `so_rpy_rotor_drag`, all `[cf21B_500]`. They all share mass 0.0434, J = diag(25, 28, 49)e-6, thrust_min 0.02136263065537499 and thrust_max 0.2.

| Field | so_rpy ([L69-82](https://github.com/learnsyslab/crazyflow/blob/c95f69bc54f830e859fee4ac5734bf571acd81f3/crazyflow/dynamics/so_rpy/params.toml#L69-L82)) | so_rpy_rotor ([L73-87](https://github.com/learnsyslab/crazyflow/blob/c95f69bc54f830e859fee4ac5734bf571acd81f3/crazyflow/dynamics/so_rpy_rotor/params.toml#L73-L87)) | so_rpy_rotor_drag ([L93-112](https://github.com/learnsyslab/crazyflow/blob/c95f69bc54f830e859fee4ac5734bf571acd81f3/crazyflow/dynamics/so_rpy_rotor_drag/params.toml#L93-L112)) |
|---|---|---|---|
| acc_coef | 0.0 | 0.0 | 0.0 |
| cmd_f_coef | 0.9459441379738676 | 0.9472350463278153 | 0.959471532998666 |
| thrust_dyn_coef [1/s] | n/a | 19.304745709956823 | 11.332539603033299 |
| rpy_coef | [-156.34812197843243, -156.34812197843243, -144.7222372741053] | same | same |
| rpy_rates_coef | [-16.300330418164553, -16.300330418164553, -17.368699336318954] | same | same |
| cmd_rpy_coef | [139.7494294272397, 139.7494294272397, 127.01037564242333] | same | same |
| drag_matrix [N/(m/s)] | n/a | n/a | diag(-0.021643637770852733, -0.021643637770852733, -0.02477138502714662) |

**MuJoCo model** [crazyflow/drones/cf21B_500.xml](https://github.com/learnsyslab/crazyflow/blob/c95f69bc54f830e859fee4ac5734bf571acd81f3/crazyflow/drones/cf21B_500.xml):

- **L3-9**, a comment titled "Platform data not used by the simulation, kept for estimators, firmware and tooling":
  - `rotor_dyn_coef_simple = 15.416891997523813`
  - `thrust_dyn_coef = 15.09965949800411`
  - `vmotor2thrust = [-0.014058926705279723, 0.04265273261724981, 0.0018327760144017432, 0.0020576974784587178]`. This is identical to the firmware `VMOTOR2THRUST0..3`.
  - `vmotor2torque = [-0.00016088354909542246, 0.0003960426420309137, -4.6274122414327404e-5, 1.8490661674309596e-5]`, marked "TODO".
  - `vmotor2rpm = [2938.3995608848436, 6001.834195381014]`, so rpm = 2938.4 + 6001.8·Vm.
  - `prop_radius = 27.5e-3`, marked "TODO check".
- **L52**: `<inertial ... mass="0.0434" diaginertia="2.3951e-5 2.3951e-5 3.2347e-5"/>`. This differs from the TOML J.
- **L72-75**: motor sites `motor0 (0.03536,-0.03536,0)`, `motor1 (-0.03536,-0.03536,0)`, `motor2 (-0.03536,0.03536,0)`, `motor3 (0.03536,0.03536,0)`. Propellers sit at z = 0.012 m (L76-87).

**Mellinger controller params** (for reference; [crazyflow/control/mellinger/params.toml L121-159](https://github.com/learnsyslab/crazyflow/blob/c95f69bc54f830e859fee4ac5734bf571acd81f3/crazyflow/control/mellinger/params.toml#L121-L159)):

- `[cf21B_500.core]`:
  - `mass = 0.0393`, with the comment "The controller is using the wrong mass by default"
  - `L = 0.035355`, same rpm2thrust and rpm2torque as above
  - `thrust2torque = 0.00593893393599368`
  - `pwm_min = 7000.0`, `pwm_max = 65535.0`
  - `thrust_min = 0.02136263065537499`, `thrust_max = 0.2`
  - `mass_thrust = 132000`, `torque_pwm_max = [32000.0]*3`
- `state2attitude`: kp [0.4, 0.4, 1.25], kd [0.2, 0.2, 0.5], ki [0.05, 0.05, 0.05], int_err_max [2, 2, 0.4].
- `attitude2force_torque` and `body_rate2force_torque`: kR [70000, 70000, 60000], kw [20000, 20000, 12000], ki_m [0, 0, 500], kd_omega [200, 200, 0], int_err_max [1, 1, 1500].

---

## Cross-source discrepancies (a simulator must choose)

| Quantity | Firmware 2026.08 | Paper (Table II / Eqs.) | Crazyflow cf21B_500 | Other |
|---|---|---|---|---|
| Mass | 0.0393 kg (guards + 350 mAh + Lighthouse deck) | 0.044 kg with guards / 0.040 kg without | 0.0434 kg | Datasheet: 34 g with legs, 37 g with guards. Paper code default 0.0445. |
| Inertia (kg·m²) | n/a | diag(3.3, 3.6, 5.9)e-5 with guards; diag(1.8, 2.4, 3)e-5 without | TOML diag(2.5, 2.8, 4.9)e-5; XML diag(2.3951, 2.3951, 3.2347)e-5 | Paper code default diag(3.3, 3.6, 7.19)e-5 |
| Moment arm per axis | 0.707 × 0.050 = 0.035355 m | ℓ/2 = 0.03535 m | L = 0.035355 m | Datasheet: 100 mm diagonal |
| Thrust curve | via Vm (cubic, `VMOTOR2THRUST*`); 0.2 N cap | cubic in Ω (Eq. 9), up to 0.289 N at Ω = 2900 rad/s | quadratic in rpm | DERIVED: crazyflow gives 0.2 N at 21,661 rpm, where the paper's Eq. 9 gives 0.2001 N, so they agree. At 10,000 rpm: crazyflow 0.0409 N vs paper 0.0469 N. |
| Yaw torque per thrust | `THRUST2TORQUE` = 0.005693 m | τ_f/F_thrust ≈ 0.0028 m at Ω = σ, and ≈ 0.0031 m at 20,000 rpm (DERIVED) | about 0.0060 m at 20,000 rpm (DERIVED); Mellinger thrust2torque 0.005939 | **The paper is about 2× lower than the firmware and crazyflow. UNVERIFIED which is right.** |
| Motor dynamics | none (open loop) | first order, T = 50 ms, plus a fixed 8 ms delay | asymmetric, rpm-quadratic `rotor_dyn_coef`; simple 15.42 1/s (τ ≈ 65 ms, DERIVED) | Paper code: `rotor_delay` 0.0204 in its default config (semantics UNVERIFIED) |
| Drag | `DRAG_B_*` = 0 (estimator) | neglected | diag(−0.02164, −0.02164, −0.02477) N/(m/s) | |

## Items I could not confirm (UNVERIFIED)

1. Motor **spin directions** (M1 CCW, M2 CW, M3 CCW, M4 CW). They are derived consistently from the mixer signs of the firmware, the paper and crazyflow. No document states them in words.
2. The BMI088 accelerometer bandwidth of "145 Hz". This comes from a firmware comment and was not checked against the Bosch datasheet. The 116 Hz gyro bandwidth comes from an enum name.
3. How the ESC (BLHeli_S/Bluejay) turns a DShot throttle value into motor voltage, i.e. whether Vm = (throttle/2047)·V_bat exactly.
4. The mapping of the paper's u ∈ [0,1] to the firmware's `motor.mN`/65535 (pre- or post-compensation). The paper also gives **no battery-voltage dependence** and **no drag coefficients**.
5. The paper's max RPM and max thrust are **derived** from K and Eq. (9). They are not stated in the paper.
6. The default config-block roll/pitch trim values used by `sensorsAccAlignToGravity` (sensors_bmi088_bmp3xx.c L550-553). These are per-device stored values.
7. The rate at which the host receives the `motor.m*_rpm`, `acc.*` and `gyro.*` logs. It depends on the log-block period the client configures.
