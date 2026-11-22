"""A cflib-compatible face for the virtual Crazyflie, so a flight script written for the real
drone runs on the simulator by swapping the URI.

Mirrors the parts of cflib 0.1.34 a SwingTwin flight script uses (same names and signatures):
  * ``cf.high_level_commander``: ``takeoff``, ``land``, ``go_to``, ``stop``, ``set_group_mask``,
    ``define_trajectory``, ``start_trajectory`` (cflib/crazyflie/high_level_commander.py);
  * ``cf.mem``: ``get_mems(MemoryElement.TYPE_TRAJ)[0]`` is a ``TrajectoryMemory`` whose
    ``trajectory`` list of ``Poly4D`` pieces is uploaded with ``write_data`` /
    ``write_data_sync`` in 24-byte memory packets (cflib/crazyflie/mem/);
  * ``cf.supervisor``: ``send_arming_request``, ``send_crash_recovery_request``,
    ``send_emergency_stop``, ``read_bitfield`` and the status properties (supervisor.py);
  * ``cf.param``: ``set_value``, ``get_value`` (returns a string, like cflib);
  * ``cf.log`` + ``LogConfig``: ``add_variable``, ``add_config``, ``start``/``stop``/``delete``,
    ``data_received_cb(timestamp, data, logconf)`` with the Crazyflie's 24-bit ms timestamp and
    values unpacked per ``fetch_as`` (floats arrive as float32, as over the radio);
  * ``SyncCrazyflie`` and ``SyncLogger`` (syncCrazyflie.py, syncLogger.py).

Time: a real script sleeps with ``time.sleep`` while the drone flies on its own. Here the
simulation advances in the caller's thread: ``cf.sleep(s)`` (or the ``sleep`` returned by
``open_link``) runs ``s`` seconds of simulated flight as fast as the CPU allows, or paced to the
wall clock with ``realtime=True``. Callbacks fire during that call, in simulated-time order.
"""

from __future__ import annotations

import struct
import time
from collections import deque
from pathlib import Path

import numpy as np

from twin_core.models.params import load_config
from twin_core.sim.crazyflie import LOG_TOC, CrazyflieSim

ALL_GROUPS = 0
MAX_LOG_PAYLOAD = 26  # LogConfig.MAX_LEN in cflib (log packet minus block id and timestamp)
MAX_LOG_BLOCKS = 16
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "cf21bl_swingtwin.yaml"
SIZE = {"uint8_t": 1, "int8_t": 1, "uint16_t": 2, "int16_t": 2, "uint32_t": 4, "int32_t": 4,
        "float": 4, "FP16": 2}
PACK = {"uint8_t": "<B", "int8_t": "<b", "uint16_t": "<H", "int16_t": "<h", "uint32_t": "<I",
        "int32_t": "<i", "float": "<f"}


class Caller:
    """cflib.utils.callbacks.Caller."""

    def __init__(self):
        self.callbacks = []

    def add_callback(self, cb):
        if cb not in self.callbacks:
            self.callbacks.append(cb)

    def remove_callback(self, cb):
        self.callbacks.remove(cb)

    def call(self, *args):
        for cb in list(self.callbacks):
            cb(*args)


# ====================================================================== logging
class LogVariable:
    def __init__(self, name: str, fetch_as: str):
        self.name, self.fetch_as = name, fetch_as


class LogConfig:
    """cflib.crazyflie.log.LogConfig (the subset used by flight scripts)."""

    MAX_LEN = MAX_LOG_PAYLOAD

    def __init__(self, name: str, period_in_ms: int):
        self.name = name
        self.period_in_ms = period_in_ms
        self.period = int(period_in_ms / 10)  # firmware unit: 10 ms
        self.variables: list[LogVariable] = []
        self.default_fetch_as: list[str] = []
        self.data_received_cb = Caller()
        self.error_cb = Caller()
        self.started_cb = Caller()
        self.added_cb = Caller()
        self.valid = False
        self.added = False
        self.started = False
        self.cf = None
        self.id = 0
        self._next_tick = None

    def add_variable(self, name: str, fetch_as: str | None = None) -> None:
        if fetch_as:
            self.variables.append(LogVariable(name, fetch_as))
        else:
            self.default_fetch_as.append(name)

    def start(self) -> None:
        if self.cf is None:
            raise AttributeError("add the config with cf.log.add_config() first")
        self.added = True
        self.started = True
        self._next_tick = self.cf.sim.tick + self.period * 10  # first sample one period later
        self.started_cb.call(self, True)

    def stop(self) -> None:
        if self.started:
            self.started = False
            self.started_cb.call(self, False)

    def delete(self) -> None:
        self.stop()
        if self.cf is not None and self in self.cf.log.log_blocks:
            self.cf.log.log_blocks.remove(self)
        self.added = False

    def _sample(self, sim) -> None:
        data = {}
        for v in self.variables:
            value = LOG_TOC[v.name][1](sim)
            if v.fetch_as == "FP16":
                value = float(np.float16(value))
            elif v.fetch_as in PACK:  # what crosses the radio: packed in the fetch type
                if v.fetch_as != "float":
                    value = int(value)
                value = struct.unpack(PACK[v.fetch_as], struct.pack(PACK[v.fetch_as], value))[0]
            data[v.name] = value
        self.data_received_cb.call(sim.tick & 0xFFFFFF, data, self)


class _Log:
    def __init__(self, cf: "SimCrazyflie"):
        self.cf = cf
        self.log_blocks: list[LogConfig] = []
        self.block_added_cb = Caller()
        self._counter = 0

    def add_config(self, logconf: LogConfig) -> None:
        """Validate against the (simulated) TOC, like cflib's Log.add_config."""
        for name in logconf.default_fetch_as:
            if name not in LOG_TOC:
                logconf.valid = False
                raise KeyError(f"Variable {name} not in TOC")
            logconf.variables.append(LogVariable(name, LOG_TOC[name][0]))
        logconf.default_fetch_as = []
        size = 0
        for var in logconf.variables:
            if var.name not in LOG_TOC:
                logconf.valid = False
                raise KeyError(f"Variable {var.name} not in TOC")
            size += SIZE[var.fetch_as]
        if size <= MAX_LOG_PAYLOAD and 0 < logconf.period < 0xFF and \
                len(self.log_blocks) < MAX_LOG_BLOCKS:
            logconf.valid = True
            logconf.cf = self.cf
            logconf.id = self._counter
            self._counter = (self._counter + 1) % 255
            self.log_blocks.append(logconf)
            self.block_added_cb.call(logconf)
        else:
            logconf.valid = False
            raise AttributeError("The log configuration is too large or has an invalid parameter")

    def _on_tick(self, sim) -> None:
        for lc in self.log_blocks:
            if lc.started and sim.tick >= lc._next_tick:
                lc._next_tick += lc.period * 10
                lc._sample(sim)

    def reset(self) -> None:
        self.log_blocks = []


# ====================================================================== memory (trajectories)
class MemoryElement:
    """cflib.crazyflie.mem.memory_element.MemoryElement (the type constants, L30-44)."""

    TYPE_I2C = 0
    TYPE_1W = 1
    TYPE_DRIVER_LED = 0x10
    TYPE_LOCO = 0x11
    TYPE_TRAJ = 0x12
    TYPE_LOCO2 = 0x13
    TYPE_LH = 0x14
    TYPE_MEMORY_TESTER = 0x15
    TYPE_DRIVER_LEDTIMING = 0x17
    TYPE_APP = 0x18
    TYPE_DECK_MEMORY = 0x19
    TYPE_DECK_MULTIRANGER = 0x1A
    TYPE_DECK_PAA3905 = 0x1B
    TYPE_DECKCTRL_DFU = 0x20
    TYPE_DECKCTRL = 0x21

    def __init__(self, id, type, size, mem_handler):
        self.id, self.type, self.size, self.mem_handler = id, type, size, mem_handler


class Poly4D:
    """cflib.crazyflie.mem.trajectory_memory.Poly4D (L32-53): one piece, 8 ascending
    coefficients per axis, packed as little-endian float32."""

    class Poly:
        def __init__(self, values=None):
            self.values = list(values) if values is not None else [0.0] * 8

    def __init__(self, duration, x=None, y=None, z=None, yaw=None):
        self.duration = duration
        self.x = x if x else self.Poly()
        self.y = y if y else self.Poly()
        self.z = z if z else self.Poly()
        self.yaw = yaw if yaw else self.Poly()

    def pack(self):
        data = bytearray()
        data += struct.pack("<ffffffff", *self.x.values)
        data += struct.pack("<ffffffff", *self.y.values)
        data += struct.pack("<ffffffff", *self.z.values)
        data += struct.pack("<ffffffff", *self.yaw.values)
        data += struct.pack("<f", self.duration)
        return data


class TrajectoryMemory(MemoryElement):
    """cflib TrajectoryMemory (trajectory_memory.py L155-234): ``trajectory`` holds the pieces;
    ``write_data`` packs them back to back from ``start_addr`` and returns the byte count;
    ``write_data_sync`` returns True only if every packet was accepted."""

    def __init__(self, id, type, size, mem_handler):
        super().__init__(id, type, size, mem_handler)
        self._write_finished_cb = None
        self._write_failed_cb = None
        self.trajectory = []

    @property
    def poly4Ds(self):  # deprecated alias kept by cflib
        return self.trajectory

    @poly4Ds.setter
    def poly4Ds(self, trajectory):
        self.trajectory = trajectory

    def write_data(self, write_finished_cb, write_failed_cb=None, start_addr=0x00):
        self._write_finished_cb = write_finished_cb
        self._write_failed_cb = write_failed_cb
        data = bytearray()
        for element in self.trajectory:
            data += element.pack()
        self.mem_handler.write(self, start_addr, data, flush_queue=True)
        return len(data)

    def write_data_sync(self, start_addr=0x00):
        result = {}
        self.write_data(lambda mem, addr: result.setdefault("ok", True),
                        write_failed_cb=lambda mem, addr: result.setdefault("ok", False),
                        start_addr=start_addr)
        return bool(result.get("ok", False))

    def write_done(self, mem, addr):
        if self._write_finished_cb and mem.id == self.id:
            self._write_finished_cb(self, addr)
            self._write_finished_cb = None
            self._write_failed_cb = None

    def write_failed(self, mem, addr):
        if mem.id == self.id:
            if self._write_failed_cb:
                self._write_failed_cb(self, addr)
            self._write_finished_cb = None
            self._write_failed_cb = None

    def disconnect(self):
        self._write_finished_cb = None
        self._write_failed_cb = None


class _Memory:
    """cflib Memory (mem/__init__.py): ``get_mems``, ``get_mem`` and ``write``. A write is split
    into 24-byte packets (``_WriteRequest.MAX_DATA_LENGTH``); a packet answered with an error
    status ends the request and calls the failure callbacks (``_handle_chan_write`` L568-605).
    Packets are applied between simulator ticks, without radio latency."""

    TRAJ_MEM_ID = 1  # memory id in the TOC (registration order; UNVERIFIED, scripts use the type)

    def __init__(self, cf: "SimCrazyflie"):
        self.cf = cf
        self.mems = [TrajectoryMemory(self.TRAJ_MEM_ID, MemoryElement.TYPE_TRAJ,
                                      cf.sim.trajectory_memory_size, self)]

    def get_mem(self, id):
        for m in self.mems:
            if m.id == id:
                return m
        return None

    def get_mems(self, type):
        return tuple(m for m in self.mems if m.type == type)

    def write(self, memory, addr, data, flush_queue=False, progress_cb=None):
        data = bytes(data)
        chunk = CrazyflieSim.MEM_WRITE_CHUNK
        for k in range(0, len(data), chunk):
            if not self.cf.sim.mem_write(addr + k, data[k:k + chunk]):
                memory.write_failed(memory, addr)
                return True
            if progress_cb is not None:
                progress_cb("Writing to memory", int(100 * min(k + chunk, len(data)) / len(data)))
        memory.write_done(memory, addr)
        return True


# ====================================================================== commanders etc.
class _HighLevelCommander:
    """cflib HighLevelCommander: same signatures; commands go to the simulated HL commander.
    The trajectory commands are packed exactly as cflib packs them (so out-of-range ids or
    piece counts fail the same way, and the time scale is rounded to float32)."""

    TRAJECTORY_LOCATION_MEM = 1
    TRAJECTORY_TYPE_POLY4D = 0
    TRAJECTORY_TYPE_POLY4D_COMPRESSED = 1
    COMMAND_START_TRAJECTORY_2 = 13
    COMMAND_DEFINE_TRAJECTORY = 6

    def __init__(self, cf):
        self._cf = cf

    def define_trajectory(self, trajectory_id, offset, n_pieces, type=TRAJECTORY_TYPE_POLY4D):
        pk = struct.pack("<BBBBIB", self.COMMAND_DEFINE_TRAJECTORY, trajectory_id,
                         self.TRAJECTORY_LOCATION_MEM, type, offset, n_pieces)
        _, tid, _, ttype, off, n = struct.unpack("<BBBBIB", pk)
        self._cf.sim.define_trajectory(tid, off, n, ttype)

    def start_trajectory(self, trajectory_id, time_scale=1.0, relative_position=False,
                         relative_yaw=False, reversed=False, group_mask=ALL_GROUPS):
        pk = struct.pack("<BBBBBBf", self.COMMAND_START_TRAJECTORY_2, group_mask,
                         relative_position, relative_yaw, reversed, trajectory_id, time_scale)
        _, _, rel_pos, rel_yaw, rev, tid, ts = struct.unpack("<BBBBBBf", pk)
        self._cf.sim.start_trajectory(tid, ts, bool(rel_pos), bool(rel_yaw), bool(rev))

    def set_group_mask(self, group_mask=ALL_GROUPS):
        pass  # one drone; group mask 0 ("all") is the only case simulated

    def takeoff(self, absolute_height_m, duration_s, group_mask=ALL_GROUPS, yaw=0.0):
        self._cf.sim.takeoff(absolute_height_m, duration_s, yaw)

    def land(self, absolute_height_m, duration_s, group_mask=ALL_GROUPS, yaw=0.0):
        self._cf.sim.land(absolute_height_m, duration_s, yaw)

    def stop(self, group_mask=ALL_GROUPS):
        self._cf.sim.stop()

    def go_to(self, x, y, z, yaw, duration_s, relative=False, linear=False,
              group_mask=ALL_GROUPS):
        self._cf.sim.go_to(x, y, z, yaw, duration_s, relative, linear)


class _Param:
    def __init__(self, cf):
        self._cf = cf

    def set_value(self, complete_name, value):
        self._cf.sim.set_param(complete_name, value)

    def get_value(self, complete_name, timeout=60):
        return str(self._cf.sim.get_param(complete_name))  # cflib stores values as strings


class _Supervisor:
    """cflib Supervisor (CRTP protocol >= 12 path)."""

    def __init__(self, cf):
        self._cf = cf

    def send_arming_request(self, do_arm: bool):
        self._cf.sim.arm(bool(do_arm))

    def send_crash_recovery_request(self):
        self._cf.sim.crash_recovery()

    def send_emergency_stop(self):
        self._cf.sim.emergency_stop()

    def send_emergency_stop_watchdog(self):
        raise NotImplementedError("the emergency-stop watchdog is not simulated")

    def read_bitfield(self) -> int:
        return int(self._cf.sim.stab.supervisor.info_bitfield)

    def _bit(self, n):
        return bool((self.read_bitfield() >> n) & 1)

    can_be_armed = property(lambda self: self._bit(0))
    is_armed = property(lambda self: self._bit(1))
    is_auto_armed = property(lambda self: self._bit(2))
    can_fly = property(lambda self: self._bit(3))
    is_flying = property(lambda self: self._bit(4))
    is_tumbled = property(lambda self: self._bit(5))
    is_locked = property(lambda self: self._bit(6))
    is_crashed = property(lambda self: self._bit(7))
    hl_control_active = property(lambda self: self._bit(8))
    hl_traj_finished = property(lambda self: self._bit(9))
    hl_control_disabled = property(lambda self: self._bit(10))


# ====================================================================== the Crazyflie object
class SimCrazyflie:
    """Stands in for ``cflib.crazyflie.Crazyflie``."""

    def __init__(self, sim: CrazyflieSim | None = None, realtime: bool = False,
                 config_path: str | Path = DEFAULT_CONFIG):
        self.sim = sim or CrazyflieSim(load_config(config_path))
        self.realtime = realtime
        self.link_uri = ""
        self.connected = Caller()
        self.fully_connected = Caller()
        self.disconnected = Caller()
        self.connection_failed = Caller()
        self.connection_lost = Caller()
        self.high_level_commander = _HighLevelCommander(self)
        self.param = _Param(self)
        self.log = _Log(self)
        self.supervisor = _Supervisor(self)
        self.mem = _Memory(self)
        self._open = False

    def open_link(self, link_uri: str) -> None:
        self.link_uri = link_uri
        self._open = True
        if self.log._on_tick not in self.sim.listeners:
            self.sim.listeners.append(self.log._on_tick)
        self.connected.call(link_uri)
        self.fully_connected.call(link_uri)

    def close_link(self) -> None:
        if self._open:
            for lc in list(self.log.log_blocks):
                lc.stop()
            if self.log._on_tick in self.sim.listeners:
                self.sim.listeners.remove(self.log._on_tick)
            self._open = False
            self.disconnected.call(self.link_uri)

    def is_connected(self) -> bool:
        return self._open

    def sleep(self, seconds: float) -> None:
        """Let ``seconds`` of flight pass (the simulated equivalent of ``time.sleep``)."""
        n = int(round(seconds / self.sim.dt))
        if not self.realtime:
            self.sim.step(n)
            return
        t0 = time.perf_counter()
        for k in range(0, n, 10):
            self.sim.step(min(10, n - k))
            lag = (k + 10) * self.sim.dt - (time.perf_counter() - t0)
            if lag > 0:
                time.sleep(lag)


class SyncCrazyflie:
    """cflib.crazyflie.syncCrazyflie.SyncCrazyflie for the simulator."""

    def __init__(self, link_uri: str, cf: SimCrazyflie | None = None):
        self.cf = cf or SimCrazyflie()
        self._link_uri = link_uri
        self._is_link_open = False

    def open_link(self):
        if self._is_link_open:
            raise Exception("Link already open")
        self.cf.open_link(self._link_uri)
        self._is_link_open = True

    def wait_for_params(self):
        pass

    def close_link(self):
        if self._is_link_open:
            self.cf.close_link()
            self._is_link_open = False

    def is_link_open(self):
        return self._is_link_open

    def __enter__(self):
        self.open_link()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close_link()


class SyncLogger:
    """cflib.crazyflie.syncLogger.SyncLogger: iterating it yields (timestamp, data, logconf);
    when no sample is waiting, the simulation is advanced until one arrives."""

    def __init__(self, crazyflie, log_config):
        self._cf = crazyflie.cf if isinstance(crazyflie, SyncCrazyflie) else crazyflie
        self._log_config = log_config if isinstance(log_config, list) else [log_config]
        self._queue = deque()
        self._is_connected = False

    def connect(self):
        if self._is_connected:
            raise Exception("Already connected")
        for config in self._log_config:
            self._cf.log.add_config(config)
            config.data_received_cb.add_callback(self._log_callback)
            config.start()
        self._is_connected = True

    def disconnect(self):
        if self._is_connected:
            for config in self._log_config:
                config.stop()
                config.delete()
                config.data_received_cb.remove_callback(self._log_callback)
            self._is_connected = False

    def is_connected(self):
        return self._is_connected

    def __iter__(self):
        return self

    def __next__(self):
        if not self._is_connected:
            raise StopIteration
        while not self._queue:
            self._cf.sim.step(1)
        return self._queue.popleft()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()

    def _log_callback(self, ts, data, logblock):
        self._queue.append((ts, data, logblock))


def open_sim_link(uri: str = "sim://cf21bl", realtime: bool = False,
                  config_path: str | Path = DEFAULT_CONFIG):
    """(SyncCrazyflie, LogConfig class, sleep function) for a ``sim://`` URI."""
    scf = SyncCrazyflie(uri, cf=SimCrazyflie(realtime=realtime, config_path=config_path))
    return scf, LogConfig, scf.cf.sleep
