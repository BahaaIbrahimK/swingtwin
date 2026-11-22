import numpy as np
import pandas as pd
import pytest

from twin_core.sensors.log_schema import (
    BLOCKS,
    MAX_BLOCK_BYTES,
    MAX_BLOCKS,
    TIME_COL,
    block_bytes,
    merge_blocks,
    raw_columns,
    to_si,
    unwrap_time,
)


@pytest.mark.parametrize("block", list(BLOCKS))
def test_every_block_fits_the_firmware_limit(block):
    assert block_bytes(block) <= MAX_BLOCK_BYTES


def test_block_and_variable_counts_within_firmware_limits():
    assert len(BLOCKS) <= MAX_BLOCKS
    assert sum(len(v) for v in BLOCKS.values()) <= 128


def test_si_column_names_are_unique():
    names = [v.si_name for vars_ in BLOCKS.values() for v in vars_]
    assert len(names) == len(set(names))


def test_unit_conversions():
    raw = pd.DataFrame({TIME_COL: [1000, 1010], "acc.x": [1.0, 0.0], "acc.y": [0.0, 0.0],
                        "acc.z": [1.0, 1.0], "gyro.x": [180.0, 0.0], "gyro.y": [0.0, 0.0],
                        "gyro.z": [0.0, -90.0]})
    si = to_si("imu", raw)
    assert si["f_bx"].iloc[0] == pytest.approx(9.81)
    assert si["w_bx"].iloc[0] == pytest.approx(np.pi)
    assert si["w_bz"].iloc[1] == pytest.approx(-np.pi / 2)
    np.testing.assert_allclose(si.index, [1.0, 1.01])


def test_invalid_rpm_becomes_nan_not_a_number():
    raw = pd.DataFrame({TIME_COL: [0, 10], "motor.m1_rpm": [60, 65535], "motor.m2_rpm": [60, 60],
                        "motor.m3_rpm": [60, 60], "motor.m4_rpm": [60, 60], "pm.vbat": [4.0, 4.0]})
    si = to_si("mot", raw)
    assert si["omega_1"].iloc[0] == pytest.approx(2 * np.pi)
    assert np.isnan(si["omega_1"].iloc[1])


def test_missing_columns_are_reported():
    with pytest.raises(KeyError, match="acc.z"):
        to_si("imu", pd.DataFrame({TIME_COL: [0], "acc.x": [0], "acc.y": [0]}))


def test_unwrap_time_removes_rollover():
    t = np.array([2**32 - 20, 2**32 - 10, 0, 10])
    np.testing.assert_array_equal(np.diff(unwrap_time(t)), [10, 10, 10])


def test_merge_aligns_offset_blocks_and_keeps_gaps():
    t = np.arange(0, 1000, 10)
    imu = pd.DataFrame({TIME_COL: t + 2, **{c: np.ones(len(t)) for c in raw_columns("imu")[1:]}})
    mot = pd.DataFrame({TIME_COL: t + 7, **{c: np.full(len(t), 600) for c in raw_columns("mot")[1:]}})
    mot = mot.drop(index=50)  # one dropped packet
    merged = merge_blocks({"imu": to_si("imu", imu), "mot": to_si("mot", mot)})
    assert merged["f_bx"].notna().all()
    assert merged["omega_1"].isna().sum() == 1  # the drop stays visible
