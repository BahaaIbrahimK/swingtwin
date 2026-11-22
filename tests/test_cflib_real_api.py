"""The facade against the real cflib 0.1.34: a script that flies on sim:// must fly on the radio.

The flight scripts reach the drone only through cflib calls. These tests compare every public
method of the facade with the real library (names, order and defaults of the parameters; type
annotations aside), the Crazyflie sub-objects the scripts use, the log variable types and the
26-byte packet limit with cflib's own type table, and the bytes of a trajectory upload, packed by
the real TrajectoryMemory and by the facade from the same pieces. No radio is needed."""

import inspect
import struct

import numpy as np
import pytest

cflib = pytest.importorskip("cflib")
from cflib.crazyflie import Crazyflie  # noqa: E402
from cflib.crazyflie.high_level_commander import HighLevelCommander  # noqa: E402
from cflib.crazyflie.log import Log, LogConfig, LogTocElement  # noqa: E402
from cflib.crazyflie.mem import MemoryElement, Poly4D  # noqa: E402
from cflib.crazyflie.mem.trajectory_memory import TrajectoryMemory  # noqa: E402
from cflib.crazyflie.param import Param  # noqa: E402
from cflib.crazyflie.supervisor import Supervisor  # noqa: E402
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie  # noqa: E402
from cflib.crazyflie.syncLogger import SyncLogger  # noqa: E402

from twin_core.sensors.log_schema import BLOCKS  # noqa: E402
from twin_core.sim import cflib_facade as F  # noqa: E402

PAIRS = [(F._HighLevelCommander, HighLevelCommander), (F.LogConfig, LogConfig), (F._Log, Log),
         (F._Param, Param), (F._Supervisor, Supervisor), (F.SyncCrazyflie, SyncCrazyflie),
         (F.SyncLogger, SyncLogger), (F.SimCrazyflie, Crazyflie),
         (F.TrajectoryMemory, TrajectoryMemory), (F.MemoryElement, MemoryElement),
         (F.Poly4D, Poly4D)]
# constructors the scripts never call directly (the facade's sub-objects take the simulator)
INTERNAL_INIT = {F._HighLevelCommander, F._Log, F._Param, F._Supervisor, F.SimCrazyflie}
FACADE_ONLY = {"sleep"}  # the simulated clock; scripts get it from connect()


def params(fn):
    """(name, kind, default) of each parameter, without type annotations."""
    return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]


def public_methods(cls):
    for name, member in inspect.getmembers(cls):
        if (name == "__init__" or not name.startswith("_")) and callable(member) \
                and not isinstance(member, type):
            yield name, member


@pytest.mark.parametrize("facade, real", PAIRS, ids=lambda c: c.__name__)
def test_every_facade_method_has_the_real_cflib_signature(facade, real):
    checked = 0
    for name, method in public_methods(facade):
        if name in FACADE_ONLY or (name == "__init__" and facade in INTERNAL_INIT):
            continue
        assert hasattr(real, name), f"{facade.__name__}.{name} does not exist in cflib"
        assert params(method) == params(getattr(real, name)), f"{facade.__name__}.{name}"
        checked += 1
    assert checked >= 1


def test_the_crazyflie_sub_objects_the_scripts_use_exist_in_both():
    real, sim = Crazyflie(), F.SimCrazyflie()
    for attr in ("high_level_commander", "log", "param", "supervisor", "mem"):
        assert hasattr(real, attr) and hasattr(sim, attr), attr
    for attr in ("data_received_cb", "add_variable", "start", "stop"):
        assert hasattr(LogConfig("a", 10), attr) and hasattr(F.LogConfig("a", 10), attr)
    for const in ("TYPE_TRAJ",):
        assert getattr(MemoryElement, const) == getattr(F.MemoryElement, const)


def test_log_blocks_use_cflib_types_and_fit_one_radio_packet():
    for block, variables in BLOCKS.items():
        size = 0
        for v in variables:
            type_id = LogTocElement.get_id_from_cstring(v.ctype)  # KeyError if cflib lacks it
            size += LogTocElement.get_size_from_id(type_id)
        assert size <= 26, f"log block {block} is {size} bytes (> 26)"


class Capture:
    """A memory handler that keeps what a TrajectoryMemory would send to the drone."""

    def __init__(self):
        self.writes = []

    def write(self, mem, addr, data, flush_queue=False):
        self.writes.append((addr, bytes(data), flush_queue))


def test_trajectory_upload_bytes_equal_the_real_cflib(rng=np.random.default_rng(7)):
    pieces = [(float(rng.uniform(0.2, 2.0)), rng.normal(size=(4, 8)).tolist()) for _ in range(5)]
    out = {}
    for name, poly, mem_cls in (("real", Poly4D, TrajectoryMemory),
                                ("facade", F.Poly4D, F.TrajectoryMemory)):
        handler = Capture()
        mem = mem_cls(id=1, type=MemoryElement.TYPE_TRAJ, size=4096, mem_handler=handler)
        mem.trajectory = [poly(T, *(poly.Poly(c) for c in coeffs)) for T, coeffs in pieces]
        n = mem.write_data(lambda m, a: None, start_addr=264)
        out[name] = (n, handler.writes)
    assert out["facade"] == out["real"]
    (addr, data, _), = out["real"][1]
    assert addr == 264 and len(data) == 5 * 132  # 4 axes x 8 float32 + duration per piece
    assert struct.unpack_from("<f", data, 128)[0] == pytest.approx(pieces[0][0])
