"""A seated MyoSuite full-body driver that operates every control with muscles.

The body is MyoSuite's ``myofullbody`` from ``myo_sim``. Its
pelvis is fixed to the seat. MuJoCo's own gravity is disabled because the
cockpit frame moves with the car: gravity and the vehicle's d'Alembert loads
are applied to the body segments instead (:mod:`.vehicle_loads`). Trunk, hips,
knees, subtalar joints, shoulders, forearm rotation and wrists are held in a
seated posture by joint-equality locks. Ankles, toes, elbows, fingers and
thumbs stay free and move only under muscle force.

Every vehicle control comes from a passive mechanism moved by body contact:

* right forefoot plantarflexion presses the throttle pedal;
* left forefoot plantarflexion presses the brake pedal;
* both hands rest in spinner cradles at 3 and 9 o'clock; push-pull elbow
  flexion/extension turns the wheel either way;
* the right index finger pulls a sequential gear paddle, the right little finger
  presses a reverse button and the left index finger an electronic
  parking-brake switch. As in production cars these are momentary: the vehicle
  latches each press, so no digit holds a button for long. Under gravity a
  rigid-capsule fingertip pressing a bottomed button rolls off it within about
  1 to 7 s, so sustained fingertip holds are outside this model's validity.
  Thumbs are not used: a single-tendon thumb press buckles under load.

The mechanisms are placed from the body's own kinematics so each one starts
1.5 mm clear of the limb that operates it. Elbows use a proportional-integral-
derivative stretch reflex on antagonist muscle excitations; everything else is
open-loop excitation. This is a scripted demonstration driver, not a trained
policy. Apart from the vehicle loads it applies no external forces.
"""

from __future__ import annotations

import fnmatch
import math
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from ._myo_sim import require_myo_sim
from .cockpit import CockpitConfig, PedalConfig, SteeringConfig, add_cockpit
from .inputs import (
    Binding,
    BipolarCalibration,
    CallbackSource,
    ControlMapper,
    SensorValue,
    UnipolarCalibration,
)
from .vehicle_loads import InertialLoads, VehicleMotion, carla_vector_to_cockpit

#: A level vehicle at rest: segments carry gravity only.
AT_REST = VehicleMotion()

#: Locked seated-posture angles in radians; unlisted locked joints keep qpos0.
SEATED_POSTURE: dict[str, float] = {
    "hip_flexion_r": 1.35,
    "hip_flexion_l": 1.35,
    "hip_adduction_r": -0.1,
    "hip_adduction_l": -0.1,
    "knee_angle_r": 1.25,
    "knee_angle_l": 1.25,
    "elv_angle_r": 1.40,
    "elv_angle_l": 1.40,
    "shoulder_elv_r": 0.7491,
    "shoulder_elv_l": 0.7491,
    "shoulder_rot_r": 0.3139,
    "shoulder_rot_l": 0.3139,
    "pro_sup_r": -0.0585,
    "pro_sup_l": -0.0585,
}
_GH_POSTURE_KEYS: frozenset[str] = frozenset(
    f"{coord}_{side}"
    for side in ("r", "l")
    for coord in ("elv_angle", "shoulder_elv", "shoulder_rot")
)
#: Free joints left to muscles; every other independent joint is locked.
FREE_JOINT_PREFIXES = (
    "ankle_angle_",
    "mtp_angle_",
    "elbow_flexion_",
    "cmc_",
    "cmc4_",
    "cmc5_",
    "node_",
    "mp_flexion",
    "ip_flexion",
    "mcp",
    "pm",
    "md",
)
ELBOW_FLEXORS = ("BIClong", "BICshort", "BRA", "BRD")
ELBOW_EXTENSORS = ("TRIlong", "TRIlat", "TRImed", "ANC")
PLANTARFLEXORS = ("soleus", "gasmed", "gaslat")


def _actuator_ids(model: mujoco.MjModel, names: tuple[str, ...]) -> list[int]:
    """Resolve ``myo_sim >= 0.3.0`` muscle actuator indices by name."""
    return [int(model.actuator(name).id) for name in names]


def _side(names: tuple[str, ...], side: str) -> tuple[str, ...]:
    return tuple(f"{name}_{side}" for name in names)


@dataclass(frozen=True)
class FingerControl:
    """A button pressed by one digit's flexors and released by its extensors.

    Args:
        flexors: Muscles that press the button.
        extensors: Muscles that hold the digit off the button when released.
        pad: Distal collision capsule whose tip presses the button.
        contact_bodies: Digit bodies allowed to touch the button.
        palm: Body the button housing is fixed to.
        intrinsics: Interossei and lumbrical co-excited with the flexors. They
            flex the knuckle so the fingertip pushes into the button instead of
            curling off it (Valero-Cuevas, Zajac and Burgar, 1998, J. Biomech.).
    """

    flexors: tuple[str, ...]
    extensors: tuple[str, ...]
    pad: str
    contact_bodies: tuple[str, ...]
    palm: str
    intrinsics: tuple[str, ...] = ()


FINGER_CONTROLS: dict[str, FingerControl] = {
    "gear": FingerControl(
        ("FDS2_r", "FDP2_r"),
        ("EIP_r", "EDC2_r"),
        "distph2_coll_r",
        ("distph2_r", "midph2_r"),
        "thirdmc_r",
        ("DI1d_r", "DI1s_r", "PI1_r", "LUM1_r"),
    ),
    "reverse": FingerControl(
        ("FDS5_r", "FDP5_r"),
        ("EDM_r", "EDC5_r"),
        "5distph_coll_r",
        ("distph5_r", "midph5_r"),
        "thirdmc_r",
        ("PI3_r", "ADM_r", "LUM4_r"),
    ),
    "park": FingerControl(
        ("FDS2_l", "FDP2_l"),
        ("EIP_l", "EDC2_l"),
        "distph2_coll_l",
        ("distph2_l", "midph2_l"),
        "thirdmc_l",
        ("DI1d_l", "DI1s_l", "PI1_l", "LUM1_l"),
    ),
}


@dataclass(frozen=True)
class FullBodyDriverConfig:
    """Mechanics and timing of the seated full-body driver.

    Args:
        timestep: MuJoCo physics step in seconds.
        control_dt: Driver control period, equal to CARLA's fixed delta.
        clearance: Initial gap between each mechanism and its limb, in metres.
        wheel_offset: Wheel plane distance in front of the hands, in metres.
        steering_angle_limit: Wheel angle mapped to full steer, in radians.
        button_travel: Finger-button travel in metres.
        button_lead: Fingertip path length before a button is reached, metres.
        press_excitation: Flexor excitation used to trace fingertip paths.
        release_tone: Tibialis anterior excitation holding released feet.
        finger_release_tone: Extensor excitation holding released digits.
        finger_intrinsic_ratio: Intrinsic excitation per unit of a pressing
            digit's flexor excitation.
        elbow_gains: Stretch-reflex proportional, integral and derivative gains.
        elbow_tone: Common co-activation of elbow flexors and extensors.
        max_gear: Highest manual gear selected by the paddle.
        settle_seconds: Passive settling time before mechanisms are placed.
        prune_locked_muscles: Remove muscles that act only on locked joints.
            Tendon constraints can transmit force across joints, so coupled
            tendons and their actuators are retained.
        vehicle_loads: Apply gravity and vehicle-motion d'Alembert loads to
            the body's segments (never to the mechanisms).
        seat_offset: Pelvis position from the vehicle reference point in
            CARLA's vehicle frame (forward, right, up), metres; it only affects
            rotational loads. The default suits a left-hand-drive car.
        steering_feel: Self-aligning wheel torque per m/s^2 of lateral vehicle
            acceleration, in N m; it acts against the turn.
        switch_hold: Time a parking-brake or reverse press must be held before
            it latches, in seconds.
        paddle_hold: Time a paddle pull must be held before it shifts, in
            seconds; it rejects brushes from the steering hand.
        reverse_requires_brake: Select or leave reverse only with the brake
            pedal pressed, the usual shift-by-wire interlock.
        strength: Peak-force scale of every muscle, applied with MyoSuite's
            ``apply_sarcopenia_to_spec`` before the cockpit is fitted (0.5
            models sarcopenia as in MyoSuite's ``Sarc`` variants).
        muscle_strength: ``(pattern, scale)`` pairs applied after ``strength``
            to muscles whose names match the ``fnmatch`` pattern, e.g.
            ``(("*_l", 0.4),)`` for a weak left side.
        fatigue: Pass excitations through MyoSuite's 3CC-r
            ``CumulativeFatigue`` (per-muscle-group rates of Rakshit et al.,
            2021) every physics step.
        fatigue_sex: ``"F"``, ``"M"`` or None for the fatigue parameters.
        initial_fatigue: Fatigued fraction of every muscle at reset.
        motor_noise_signal: Signal-dependent excitation noise (fraction of the
            command), MyoSuite's ``MotorNoiseCfg``; one draw per muscle and
            control period (Harris and Wolpert, 1998).
        motor_noise_constant: Additive excitation noise standard deviation.
        posture: ``(joint, angle)`` overrides of the seated posture, e.g. a
            reclined trunk; mechanisms are placed for the resulting body.
        interfaces: ``embodied_ui.Interface`` objects composed into the
            driver model with MyoSuite's ``ModelBuilder`` (dashboard
            buttons, stalks, touchscreens, displays, lamps). Their feel acts
            every physics step and :meth:`FullBodyDriver.interface_reading`
            reads them once per control period. Poses are in the seated
            body's frame (``embodied_ui.MYOSUITE_SEATED``: x left, y
            backward, z up) or relative to a mount body such as the wheel.
    """

    timestep: float = 0.001
    control_dt: float = 0.02
    clearance: float = 0.0015
    wheel_offset: float = 0.12
    steering_angle_limit: float = 0.6
    button_travel: float = 0.006
    button_lead: float = 0.008
    press_excitation: float = 0.08
    release_tone: float = 0.02
    finger_release_tone: float = 0.15
    finger_intrinsic_ratio: float = 1.0
    elbow_gains: tuple[float, float, float] = (4.0, 8.0, 0.2)
    elbow_tone: float = 0.02
    max_gear: int = 3
    settle_seconds: float = 3.0
    prune_locked_muscles: bool = False
    vehicle_loads: bool = True
    seat_offset: tuple[float, float, float] = (-0.1, -0.37, 0.6)
    steering_feel: float = 0.25
    switch_hold: float = 0.2
    paddle_hold: float = 0.1
    reverse_requires_brake: bool = True
    strength: float = 1.0
    muscle_strength: tuple[tuple[str, float], ...] = ()
    fatigue: bool = False
    fatigue_sex: str | None = None
    initial_fatigue: float = 0.0
    motor_noise_signal: float = 0.0
    motor_noise_constant: float = 0.0
    posture: tuple[tuple[str, float], ...] = ()
    interfaces: tuple[Any, ...] = ()

    @classmethod
    def fast(cls, **overrides: Any) -> FullBodyDriverConfig:
        """Return the benchmarked fast preset: 2 ms physics and pruned muscles."""
        return cls(**{"timestep": 0.002, "prune_locked_muscles": True, **overrides})

    def __post_init__(self) -> None:
        for name in (
            "timestep",
            "control_dt",
            "clearance",
            "wheel_offset",
            "steering_angle_limit",
            "button_travel",
            "button_lead",
            "press_excitation",
            "settle_seconds",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.press_excitation > 1:
            raise ValueError("press_excitation must be an excitation in (0, 1]")
        steps = self.control_dt / self.timestep
        if not math.isclose(steps, round(steps), rel_tol=0, abs_tol=1e-9):
            raise ValueError("control_dt must be a whole number of timesteps")
        if any(isinstance(value, bool) for value in self.seat_offset):
            raise ValueError("seat_offset must contain three finite numbers")
        offset = tuple(float(value) for value in self.seat_offset)
        if len(offset) != 3 or not all(math.isfinite(value) for value in offset):
            raise ValueError("seat_offset must contain three finite numbers")
        object.__setattr__(self, "seat_offset", offset)
        if any(isinstance(value, bool) for value in self.elbow_gains):
            raise ValueError("elbow_gains must contain three finite non-negative gains")
        gains = tuple(float(value) for value in self.elbow_gains)
        if len(gains) != 3 or not all(
            math.isfinite(value) and value >= 0 for value in gains
        ):
            raise ValueError("elbow_gains must contain three finite non-negative gains")
        object.__setattr__(self, "elbow_gains", gains)
        for name in ("switch_hold", "paddle_hold", "steering_feel"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in (
            "release_tone",
            "finger_release_tone",
            "finger_intrinsic_ratio",
            "elbow_tone",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be an excitation in [0, 1]")
        for name in (
            "prune_locked_muscles",
            "vehicle_loads",
            "reverse_requires_brake",
            "fatigue",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        if (
            isinstance(self.max_gear, bool)
            or not isinstance(self.max_gear, int)
            or not 1 <= self.max_gear < 2**31
        ):
            raise ValueError("max_gear must be a positive signed 32-bit integer")
        if (
            isinstance(self.strength, bool)
            or not math.isfinite(self.strength)
            or not 0 < self.strength <= 2
        ):
            raise ValueError("strength must be in (0, 2]")
        if any(isinstance(scale, bool) for _, scale in self.muscle_strength):
            raise ValueError("muscle_strength scales must be in (0, 2]")
        pairs = tuple((str(name), float(scale)) for name, scale in self.muscle_strength)
        if any(not math.isfinite(scale) or not 0 < scale <= 2 for _, scale in pairs):
            raise ValueError("muscle_strength scales must be in (0, 2]")
        object.__setattr__(self, "muscle_strength", pairs)
        if self.fatigue_sex not in (None, "F", "M"):
            raise ValueError("fatigue_sex must be 'F', 'M' or None")
        if (
            isinstance(self.initial_fatigue, bool)
            or not math.isfinite(self.initial_fatigue)
            or not 0 <= self.initial_fatigue < 1
        ):
            raise ValueError("initial_fatigue must be in [0, 1)")
        for name in ("motor_noise_signal", "motor_noise_constant"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if any(isinstance(angle, bool) for _, angle in self.posture):
            raise ValueError("posture angles must be finite")
        posture = tuple((str(name), float(angle)) for name, angle in self.posture)
        if any(not math.isfinite(angle) for _, angle in posture):
            raise ValueError("posture angles must be finite")
        object.__setattr__(self, "posture", posture)
        interfaces = tuple(self.interfaces)
        for interface in interfaces:
            if not (
                callable(getattr(interface, "attach", None))
                and callable(getattr(interface, "bind", None))
            ):
                raise TypeError("interfaces must be embodied_ui.Interface objects")
        object.__setattr__(self, "interfaces", interfaces)


@dataclass(frozen=True)
class DriverIntent:
    """One control period of the scripted motor program.

    Values are muscle excitations in [0, 1] or a reflex set-point offset; they
    are never vehicle controls. CARLA controls are measured from mechanisms.

    Args:
        right_foot: Right plantarflexor excitation (throttle pedal).
        left_foot: Left plantarflexor excitation (brake pedal).
        steer: Push-pull elbow set-point offset in radians; positive turns the
            wheel clockwise (right elbow extends, left elbow flexes).
        gear_finger: Right index flexor excitation (sequential gear paddle).
        reverse_finger: Right little-finger flexor excitation (reverse button;
            each press toggles reverse).
        park_finger: Left index flexor excitation (parking-brake switch; each
            press toggles the parking brake).
    """

    right_foot: float = 0.0
    left_foot: float = 0.0
    steer: float = 0.0
    gear_finger: float = 0.0
    reverse_finger: float = 0.0
    park_finger: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "right_foot",
            "left_foot",
            "gear_finger",
            "reverse_finger",
            "park_finger",
        ):
            raw = getattr(self, name)
            if isinstance(raw, bool):
                raise ValueError(f"{name} must be a finite excitation in [0, 1]")
            value = float(raw)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite excitation in [0, 1]")
            object.__setattr__(self, name, value)
        if isinstance(self.steer, bool):
            raise ValueError("steer must be a finite offset within 0.5 rad")
        steer = float(self.steer)
        if not math.isfinite(steer) or abs(steer) > 0.5:
            raise ValueError("steer must be a finite offset within 0.5 rad")
        object.__setattr__(self, "steer", steer)


class _PressEdges:
    """Presses above 60% travel for ``hold_samples`` distinct simulation times.

    A press is reported once, when it has been held long enough and its
    condition allows it, and ends when the travel falls below 30%. Holding
    rejects brief brushes, as the detent of a production paddle or switch
    does. Reading the same data twice never reports a press twice; the mapper
    must sample during each press, as ``CarlaBridge`` does every frame.
    """

    def __init__(
        self,
        sensor: str,
        travel: float,
        hold_samples: int = 1,
        *,
        sensor_adr: int | None = None,
    ) -> None:
        if isinstance(hold_samples, bool) or int(hold_samples) < 1:
            raise ValueError("hold_samples must be a positive integer")
        self.sensor = sensor
        self.travel = float(travel)
        self.hold_samples = int(hold_samples)
        self._sensor_adr = sensor_adr
        self._pressed = False
        self._held = 0
        self._last_time: float | None = None

    def _release(self) -> None:
        self._pressed = False
        self._held = 0

    def _rising(self, data: mujoco.MjData, allowed: bool = True) -> bool:
        time = float(data.time)
        if time == self._last_time:
            return False
        self._last_time = time
        sensordata = getattr(data, "sensordata", None)
        raw = (
            float(sensordata[self._sensor_adr])
            if sensordata is not None and self._sensor_adr is not None
            else float(data.sensor(self.sensor).data[0])
        )
        fraction = raw / self.travel
        if fraction > 0.6 and not self._pressed:
            self._held += 1
            if self._held >= self.hold_samples and allowed:
                self._pressed = True
                return True
        elif fraction < 0.3:
            self._release()
        return False


class SequentialShifter(_PressEdges):
    """Count measured paddle pulls into gears; 0 is automatic.

    Each pull selects the next manual gear, and a pull at ``max_gear``
    returns to automatic.

    Args:
        sensor: Paddle position sensor name.
        travel: Full paddle travel in metres.
        max_gear: Highest manual gear.
        hold_samples: Readings above 60% travel that make a pull.
    """

    def __init__(
        self,
        sensor: str,
        travel: float,
        max_gear: int,
        hold_samples: int = 1,
        *,
        sensor_adr: int | None = None,
    ) -> None:
        super().__init__(sensor, travel, hold_samples, sensor_adr=sensor_adr)
        self.max_gear = int(max_gear)
        self.reset()

    def reset(self) -> None:
        """Return to automatic with the paddle considered released."""
        self.gear = 0
        self._release()
        self._last_time = None

    def read_gear(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Update from the paddle sensor and return the selected gear."""
        if self._rising(data):
            self.gear = 0 if self.gear >= self.max_gear else self.gear + 1
        return float(self.gear)

    def read_manual(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Return 1 when a manual gear is selected; call after ``read_gear``."""
        return 1.0 if self.gear else 0.0


class LatchingSwitch(_PressEdges):
    """A momentary push switch whose state the vehicle latches.

    Each press toggles the state, as an electronic parking-brake switch or a
    shift-by-wire reverse button does, so the digit need not hold it. As in
    production cars a press must be held and meet ``interlock`` (for example
    a pressed brake pedal) before it toggles, so a brief brush from steering
    never latches.

    Args:
        sensor: Button position sensor name.
        travel: Full button travel in metres.
        hold_samples: Readings above 60% travel required to toggle.
        interlock: Optional condition on the model state required to toggle.
    """

    def __init__(
        self,
        sensor: str,
        travel: float,
        *,
        hold_samples: int = 1,
        interlock: Callable[[mujoco.MjModel, mujoco.MjData], bool] | None = None,
        sensor_adr: int | None = None,
    ) -> None:
        super().__init__(sensor, travel, hold_samples, sensor_adr=sensor_adr)
        self.interlock = interlock
        self.reset()

    def reset(self) -> None:
        """Disengage with the button considered released."""
        self.engaged = False
        self._release()
        self._last_time = None

    def read(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Update from the button sensor and return 1 while engaged."""
        allowed = self.interlock is None or self.interlock(model, data)
        if self._rising(data, allowed):
            self.engaged = not self.engaged
        return 1.0 if self.engaged else 0.0


class _Reflex:
    """PID stretch reflex driving antagonist muscles toward an angle set-point."""

    def __init__(
        self,
        model: mujoco.MjModel,
        joint: str,
        flexors: tuple[str, ...],
        extensors: tuple[str, ...],
        gains: tuple[float, float, float],
        tone: float,
    ) -> None:
        index = model.joint(joint).id
        self.qpos = int(model.jnt_qposadr[index])
        self.dof = int(model.jnt_dofadr[index])
        self.flexors = _actuator_ids(model, flexors)
        self.extensors = _actuator_ids(model, extensors)
        self._flexor_ids: NDArray[np.intp] = np.asarray(self.flexors, dtype=np.intp)
        self._extensor_ids: NDArray[np.intp] = np.asarray(self.extensors, dtype=np.intp)
        self.gains = gains
        self.tone = tone
        self.setpoint = 0.0
        self.integral = 0.0

    def apply(self, data: mujoco.MjData, setpoint: float, dt: float) -> None:
        kp, ki, kd = self.gains
        error = setpoint - float(data.qpos[self.qpos])
        self.integral = max(-0.1, min(0.1, self.integral + error * dt))
        drive = kp * error + ki * self.integral - kd * float(data.qvel[self.dof])
        data.ctrl[self._flexor_ids] = max(0.0, min(1.0, self.tone + drive))
        data.ctrl[self._extensor_ids] = max(0.0, min(1.0, self.tone - drive))


def _frame(y_axis: np.ndarray, x_hint: np.ndarray) -> tuple[float, float, float, float]:
    y = np.asarray(y_axis, dtype=float)
    y = y / np.linalg.norm(y)
    x = np.asarray(x_hint, dtype=float) - np.dot(x_hint, y) * y
    x = x / np.linalg.norm(x)
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, np.column_stack([x, y, np.cross(x, y)]).ravel())
    return tuple(float(v) for v in quaternion)  # type: ignore[return-value]


def _local(rotation: np.ndarray, origin: np.ndarray, point: np.ndarray) -> np.ndarray:
    return rotation.T @ (np.asarray(point) - origin)


def _local_quat(
    rotation: np.ndarray, quaternion: tuple[float, ...]
) -> tuple[float, ...]:
    world = np.zeros(9)
    mujoco.mju_quat2Mat(world, np.asarray(quaternion))
    local = np.zeros(4)
    mujoco.mju_mat2Quat(local, (rotation.T @ world.reshape(3, 3)).ravel())
    return tuple(float(v) for v in local)


def _find_body(spec: mujoco.MjSpec, name: str) -> mujoco.MjsBody:
    """Find a body by iteration; MuJoCo 3.6 name lookup misses attached specs."""
    for body in spec.bodies:
        if body.name == name:
            return body
    raise KeyError(f"body does not exist: {name!r}")


def _find_joint(spec: mujoco.MjSpec, name: str) -> mujoco.MjsJoint:
    """Find a joint by iteration; MuJoCo 3.6 name lookup misses attached specs."""
    for joint in spec.joints:
        if joint.name == name:
            return joint
    raise KeyError(f"joint does not exist: {name!r}")


@contextmanager
def _suppress_empty_prefix_warning() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Attaching a spec with an empty prefix.*",
            category=UserWarning,
        )
        yield


def _compile(spec: mujoco.MjSpec) -> mujoco.MjModel:
    with _suppress_empty_prefix_warning():
        return spec.compile()


_RAW_BODY_CACHE: tuple[str | None, Any, mujoco.MjSpec] | None = None


def _load_raw_body_spec() -> mujoco.MjSpec:
    global _RAW_BODY_CACHE
    myo_sim = require_myo_sim()
    origin = getattr(myo_sim, "__file__", None)
    loader = myo_sim.load_spec
    if (
        _RAW_BODY_CACHE is None
        or _RAW_BODY_CACHE[0] != origin
        or _RAW_BODY_CACHE[1] is not loader
    ):
        with _suppress_empty_prefix_warning():
            spec = loader("myofullbody")
            # Reflexes, strength patterns and recordings use source muscle names.
            # Normalize the labels once, before settling or pruning the body.
            source_name = getattr(myo_sim, "source_name", None)
            if source_name is not None:
                for actuator in spec.actuators:
                    actuator.name = source_name(actuator.name)
            _RAW_BODY_CACHE = (origin, loader, spec)
    return _RAW_BODY_CACHE[2].copy()


def _posture(
    config: FullBodyDriverConfig, model: mujoco.MjModel | None = None
) -> dict[str, float]:
    del model
    return {**SEATED_POSTURE, **dict(config.posture)}


def _scalar_posture(posture: dict[str, float]) -> dict[str, float]:
    return {
        name: value for name, value in posture.items() if name not in _GH_POSTURE_KEYS
    }


def _lock_glenohumeral_posture(spec: mujoco.MjSpec, posture: dict[str, float]) -> None:
    """Bake clinical Holzbaur shoulder angles into ``humerus_{r,l}`` frames."""
    from myo_sim.physics.gh_kinematics import holzbaur_to_gh_quat  # type: ignore[import-untyped]

    rot: NDArray[np.float64] = np.zeros(9, dtype=np.float64)
    q_locked: NDArray[np.float64] = np.zeros(4, dtype=np.float64)
    for side in ("r", "l"):
        q_gh = np.asarray(
            holzbaur_to_gh_quat(
                posture[f"elv_angle_{side}"],
                posture[f"shoulder_elv_{side}"],
                posture[f"shoulder_rot_{side}"],
                side=side,
            ),
            dtype=float,
        )
        mujoco.mju_quat2Mat(rot, q_gh)
        r_gh = rot.reshape(3, 3)
        humerus = _find_body(spec, f"humerus_{side}")
        mujoco.mju_mulQuat(q_locked, np.asarray(humerus.quat, dtype=float), q_gh)
        humerus.quat = q_locked.copy()
        for joint in humerus.joints:
            if joint.type == mujoco.mjtJoint.mjJNT_SLIDE:
                joint.axis = r_gh.T @ np.asarray(joint.axis, dtype=float)


def _is_muscle_actuator(actuator: mujoco.MjsActuator) -> bool:
    return bool(
        actuator.dyntype == mujoco.mjtDyn.mjDYN_MUSCLE
        or actuator.gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
    )


def _scale_dgf_userdata(actuator: mujoco.MjsActuator, scale: float) -> None:
    if len(actuator.userdata) >= 2 and float(actuator.userdata[0]) in (1.0, 2.0):
        userdata = np.array(actuator.userdata, dtype=float)
        userdata[1] *= scale
        actuator.userdata = userdata


def _scale_strength(spec: mujoco.MjSpec, config: FullBodyDriverConfig) -> None:
    """Scale peak forces uniformly with MyoSuite, then by name pattern."""
    from myosuite.core.muscle_conditions import apply_sarcopenia_to_spec

    # Also resolves automatic peak forces into explicit, scalable values.
    with _suppress_empty_prefix_warning():
        apply_sarcopenia_to_spec(spec, force_scale=config.strength)
    if config.strength != 1.0:
        for actuator in spec.actuators:
            if _is_muscle_actuator(actuator):
                _scale_dgf_userdata(actuator, config.strength)
    for pattern, scale in config.muscle_strength:
        matched = [
            actuator
            for actuator in spec.actuators
            if _is_muscle_actuator(actuator)
            and fnmatch.fnmatchcase(actuator.name, pattern)
        ]
        if not matched:
            raise ValueError(f"muscle_strength pattern {pattern!r} matches no muscle")
        for actuator in matched:
            actuator.gainprm[2] = float(actuator.gainprm[2]) * scale
            if actuator.biastype == mujoco.mjtBias.mjBIAS_MUSCLE:
                actuator.biasprm[2] = float(actuator.biasprm[2]) * scale
            _scale_dgf_userdata(actuator, scale)


def _body_spec(config: FullBodyDriverConfig) -> mujoco.MjSpec:
    spec = _load_raw_body_spec()
    spec.delete(_find_joint(spec, "root"))
    spec.option.gravity[:] = 0
    spec.option.timestep = config.timestep
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, 1280)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, 720)
    model = _compile(spec)
    posture = _posture(config, model)
    valid_joints = {model.joint(i).name for i in range(model.njnt)} | _GH_POSTURE_KEYS
    unknown = set(posture) - valid_joints
    if unknown:
        raise ValueError(f"posture names unknown joints: {sorted(unknown)}")
    scalar = {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}
    nonscalar_posture = [
        name
        for name in posture
        if name not in _GH_POSTURE_KEYS
        and int(model.jnt_type[model.joint(name).id]) not in scalar
    ]
    if nonscalar_posture:
        names = sorted(nonscalar_posture)
        raise ValueError(
            f"posture only supports scalar hinge and slide joints: {names}"
        )
    _lock_glenohumeral_posture(spec, posture)
    scalar_posture = _scalar_posture(posture)
    coupled = {
        int(model.eq_obj1id[i])
        for i in range(model.neq)
        if int(model.eq_type[i]) == int(mujoco.mjtEq.mjEQ_JOINT)
    }
    for index in range(model.njnt):
        name = model.joint(index).name
        if index in coupled or name.startswith(FREE_JOINT_PREFIXES):
            continue
        if int(model.jnt_type[index]) not in scalar:
            spec.delete(_find_joint(spec, name))
            continue
        q0 = float(model.qpos0[model.jnt_qposadr[index]])
        value = scalar_posture.get(name, q0)
        equality = spec.add_equality(
            name=f"seat_{name}", type=mujoco.mjtEq.mjEQ_JOINT, name1=name
        )
        # Single-joint mjEQ_JOINT enforces q - qpos0 = data[0].
        data = np.zeros(len(equality.data))
        data[0] = value - q0
        equality.data = data
    if config.strength != 1.0 or config.muscle_strength:
        _scale_strength(spec, config)
    if config.prune_locked_muscles:
        _prune_locked_muscles(spec, scalar_posture)
    return spec


def _prune_locked_muscles(spec: mujoco.MjSpec, posture: dict[str, float]) -> None:
    """Remove muscles, and their tendons, that cross only posture-locked joints.

    Their forces act only on locked joints and are absorbed by the locks, so
    they cannot move the free limbs; computing their tendon paths dominates
    the step cost. Moment arms are checked at the seated pose and at a pose
    with every free joint displaced, so a crossing muscle is never removed.
    """
    model = _compile(spec)
    free_dofs = [
        int(model.jnt_dofadr[index])
        for index in range(model.njnt)
        if model.joint(index).name.startswith(FREE_JOINT_PREFIXES)
    ]
    data = mujoco.MjData(model)
    for name, value in posture.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    crossing = np.zeros(model.nu, dtype=bool)
    moments = np.zeros((model.nu, model.nv))
    coupled_tendons = {
        name
        for equality in spec.equalities
        if equality.type == mujoco.mjtEq.mjEQ_TENDON
        for name in (equality.name1, equality.name2)
    }
    for displacement in (0.0, 0.15):
        for index in range(model.njnt):
            name = model.joint(index).name
            # Tendon constraints determine slide positions for internal nodes.
            if name.startswith(FREE_JOINT_PREFIXES) and not name.startswith("node_"):
                low, high = model.jnt_range[index]
                address = model.jnt_qposadr[index]
                data.qpos[address] = np.clip(displacement, low, high)
        mujoco.mj_forward(model, data)
        mujoco.mju_sparse2dense(
            moments,
            data.actuator_moment,
            data.moment_rownnz,
            data.moment_rowadr,
            data.moment_colind,
        )
        crossing |= np.any(np.abs(moments[:, free_dofs]) > 1e-9, axis=1)
    pruned = {model.actuator(index).name for index in np.flatnonzero(~crossing)}
    tendons = set()
    for actuator in list(spec.actuators):
        if actuator.name in pruned and actuator.target not in coupled_tendons:
            tendons.add(actuator.target)
            spec.delete(actuator)
    used = {actuator.target for actuator in spec.actuators} | {
        sensor.objname for sensor in spec.sensors
    }
    for tendon in list(spec.tendons):
        if tendon.name in tendons and tendon.name not in used:
            spec.delete(tendon)


#: Settled elbow angle of the solved seated arm posture, in radians.
REST_ELBOW = 0.3784


_FINGER_FIELDS = {
    "gear_finger": FINGER_CONTROLS["gear"],
    "reverse_finger": FINGER_CONTROLS["reverse"],
    "park_finger": FINGER_CONTROLS["park"],
}


def _muscle_groups() -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """Agonists and released-state antagonists of each motor-program channel."""
    groups: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
        "right_foot": (tuple(f"{name}_r" for name in PLANTARFLEXORS), ("tibant_r",)),
        "left_foot": (tuple(f"{name}_l" for name in PLANTARFLEXORS), ("tibant_l",)),
    }
    for field, control in _FINGER_FIELDS.items():
        groups[field] = (control.flexors, control.extensors)
    return groups


@dataclass(frozen=True)
class _ExcitationPlan:
    """Actuator indices of every channel, resolved once per model."""

    groups: tuple[tuple[str, np.ndarray, np.ndarray], ...]
    intrinsics: tuple[tuple[str, np.ndarray], ...]
    foot_release: tuple[tuple[str, np.ndarray], ...] = ()


def _excitation_plan(model: mujoco.MjModel) -> _ExcitationPlan:
    def ids(names: tuple[str, ...]) -> np.ndarray:
        return np.asarray(_actuator_ids(model, names), dtype=np.intp)

    # Anterior-compartment dorsiflexion strength is partitioned across tibialis
    # anterior and the long toe extensors in myo_sim >= 0.3.
    foot_release = (
        ("right_foot", ids(("edl_r", "ehl_r"))),
        ("left_foot", ids(("edl_l", "ehl_l"))),
    )
    return _ExcitationPlan(
        groups=tuple(
            (name, ids(agonists), ids(antagonists))
            for name, (agonists, antagonists) in _muscle_groups().items()
        ),
        intrinsics=tuple(
            (field, ids(finger.intrinsics)) for field, finger in _FINGER_FIELDS.items()
        ),
        foot_release=foot_release,
    )


def _excite_ctrl(
    plan: _ExcitationPlan,
    ctrl: np.ndarray,
    config: FullBodyDriverConfig,
    levels: dict[str, float],
) -> None:
    """Write channel excitations and released antagonist tones into ``ctrl``."""
    for name, agonists, antagonists in plan.groups:
        level = levels.get(name, 0.0)
        if level > 0:
            ctrl[agonists] = level
        else:
            ctrl[antagonists] = (
                config.release_tone
                if name.endswith("_foot")
                else config.finger_release_tone
            )
    for field, synergists in plan.foot_release:
        if levels.get(field, 0.0) <= 0:
            ctrl[synergists] = config.release_tone
    for field, intrinsics in plan.intrinsics:
        level = levels.get(field, 0.0)
        if level > 0:
            ctrl[intrinsics] = min(1.0, config.finger_intrinsic_ratio * level)


def _excite(
    plan: _ExcitationPlan,
    data: mujoco.MjData,
    config: FullBodyDriverConfig,
    levels: dict[str, float],
) -> None:
    """Excite pressing groups; hold every released group with antagonist tone."""
    _excite_ctrl(plan, data.ctrl, config, levels)


def _is_mechanism(name: str) -> bool:
    return name.startswith(("cockpit_", "cradle_")) or name.endswith("_button_body")


def _body_loads(
    model: mujoco.MjModel, config: FullBodyDriverConfig
) -> InertialLoads | None:
    """Vehicle loads on every human segment; mechanisms are gravity-balanced."""
    if not config.vehicle_loads:
        return None
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    pelvis = data.xpos[model.body("pelvis").id]
    origin = pelvis - carla_vector_to_cockpit(config.seat_offset)
    bodies = [
        index
        for index in range(1, model.nbody)
        if not _is_mechanism(model.body(index).name)
    ]
    return InertialLoads(model, bodies, origin)


def _settle(
    model: mujoco.MjModel, config: FullBodyDriverConfig
) -> tuple[mujoco.MjData, dict[str, float]]:
    data = mujoco.MjData(model)
    for name, value in _scalar_posture(_posture(config, model)).items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    for side in "rl":
        data.qpos[model.jnt_qposadr[model.joint(f"elbow_flexion_{side}").id]] = (
            REST_ELBOW
        )
    mujoco.mj_forward(model, data)
    reflexes = _reflexes(model, config)
    loads = _body_loads(model, config)
    plan = _excitation_plan(model)
    base_ctrl = np.zeros(model.nu, dtype=float)
    _excite_ctrl(plan, base_ctrl, config, {})
    for _ in range(round(config.settle_seconds / config.timestep)):
        np.copyto(data.ctrl, base_ctrl)
        for reflex in reflexes.values():
            reflex.apply(data, REST_ELBOW, config.timestep)
        if loads is not None:
            loads.apply(data, AT_REST)
        mujoco.mj_step(model, data)
    return data, {side: reflex.integral for side, reflex in reflexes.items()}


def _reflexes(
    model: mujoco.MjModel,
    config: FullBodyDriverConfig,
    integrals: dict[str, float] | None = None,
) -> dict[str, _Reflex]:
    reflexes = {
        side: _Reflex(
            model,
            f"elbow_flexion_{side}",
            _side(ELBOW_FLEXORS, side),
            _side(ELBOW_EXTENSORS, side),
            config.elbow_gains,
            config.elbow_tone,
        )
        for side in "rl"
    }
    for side, value in (integrals or {}).items():
        reflexes[side].integral = value
    return reflexes


def _motion(
    model: mujoco.MjModel, qpos: np.ndarray, joint: str, body: str, delta: float
) -> tuple[np.ndarray, np.ndarray]:
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    start = data.xpos[model.body(body).id].copy()
    data.qpos[model.jnt_qposadr[model.joint(joint).id]] += delta
    mujoco.mj_kinematics(model, data)
    step = data.xpos[model.body(body).id] - start
    return start, step / np.linalg.norm(step)


def _pad_point(model: mujoco.MjModel, data: mujoco.MjData, geom: str) -> np.ndarray:
    index = model.geom(geom).id
    axis = data.geom_xmat[index].reshape(3, 3)[:, 2] * model.geom_size[index][1]
    centre = data.geom_xpos[index]
    origin = data.xpos[model.geom_bodyid[index]]
    ends = (centre + axis, centre - axis)
    return max(ends, key=lambda end: float(np.linalg.norm(end - origin))).copy()


def _pad_path(
    model: mujoco.MjModel,
    rest: mujoco.MjData,
    field: str,
    control: FingerControl,
    config: FullBodyDriverConfig,
    integrals: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    data = mujoco.MjData(model)
    data.qpos[:] = rest.qpos
    data.act[:] = rest.act
    mujoco.mj_forward(model, data)
    reflexes = _reflexes(model, config, integrals)
    loads = _body_loads(model, config)
    plan = _excitation_plan(model)
    previous = _pad_point(model, data, control.pad)
    length = 0.0
    for _ in range(round(1.0 / config.timestep)):
        data.ctrl[:] = 0
        for reflex in reflexes.values():
            reflex.apply(data, REST_ELBOW, config.timestep)
        _excite(plan, data, config, {field: config.press_excitation})
        if loads is not None:
            loads.apply(data, AT_REST)
        mujoco.mj_step(model, data)
        point = _pad_point(model, data, control.pad)
        step = float(np.linalg.norm(point - previous))
        if length + step >= config.button_lead:
            direction = (point - previous) / step
            # The pad surface leads the capsule end point by the capsule radius.
            radius = float(model.geom_size[model.geom(control.pad).id][0])
            return point + radius * direction, direction
        length += step
        previous = point
    raise RuntimeError(f"{control.pad} did not move {config.button_lead} m")


@dataclass
class _Layout:
    pedals: dict[str, tuple[np.ndarray, np.ndarray]]
    hands: dict[str, np.ndarray]
    tangent: np.ndarray
    buttons: dict[str, tuple[np.ndarray, np.ndarray]]
    palms: dict[str, tuple[np.ndarray, np.ndarray]]


def _layout(
    model: mujoco.MjModel,
    rest: mujoco.MjData,
    config: FullBodyDriverConfig,
    integrals: dict[str, float],
) -> _Layout:
    qpos = rest.qpos.copy()
    pedals = {
        side: _motion(model, qpos, f"ankle_angle_{side}", f"toes_{side}", -0.02)
        for side in "rl"
    }
    hands = {
        side: 0.5
        * (
            rest.xpos[model.body(f"secondmc_{side}").id]
            + rest.xpos[model.body(f"fifthmc_{side}").id]
        )
        for side in "rl"
    }
    tangent = np.sum(
        [
            _motion(model, qpos, f"elbow_flexion_{side}", f"capitate_{side}", 0.02)[1]
            for side in "rl"
        ],
        axis=0,
    )
    tangent = tangent / np.linalg.norm(tangent)
    fields = {"gear": "gear_finger", "reverse": "reverse_finger", "park": "park_finger"}
    buttons = {
        name: _pad_path(model, rest, fields[name], control, config, integrals)
        for name, control in FINGER_CONTROLS.items()
    }
    palms = {
        name: (
            rest.xpos[model.body(name).id].copy(),
            rest.xmat[model.body(name).id].reshape(3, 3).copy(),
        )
        for name in {control.palm for control in FINGER_CONTROLS.values()}
    }
    return _Layout(pedals, hands, tangent, buttons, palms)


def _build(
    config: FullBodyDriverConfig,
    layout: _Layout,
    shifts: dict[str, float],
    body_spec: mujoco.MjSpec | None = None,
) -> tuple[mujoco.MjModel, CockpitConfig]:
    from myosuite.core.model_builder import ModelBuilder

    tangent = layout.tangent
    forward = np.array([0.0, -1.0, 0.0])
    axis = forward - np.dot(forward, tangent) * tangent
    axis /= np.linalg.norm(axis)
    middle = 0.5 * (layout.hands["r"] + layout.hands["l"])
    right = layout.hands["r"] - middle
    right -= np.dot(right, axis) * axis
    radius = float(np.linalg.norm(right))
    right /= radius
    hub = middle + config.wheel_offset * axis
    wheel_rotation = np.column_stack([right, axis, np.cross(right, axis)])
    pedals = {}
    for side, control in (("r", "throttle"), ("l", "brake")):
        ball, direction = layout.pedals[side]
        pedals[control] = (
            tuple(ball + (0.03 + shifts.get(control, 0.0)) * direction),
            _frame(direction, np.array([-1.0, 0.0, 0.0])),
        )
    cockpit = CockpitConfig(
        throttle=PedalConfig(
            position=pedals["throttle"][0],
            quaternion=pedals["throttle"][1],
            half_size=(0.045, 0.008, 0.07),
        ),
        brake=PedalConfig(
            position=pedals["brake"][0],
            quaternion=pedals["brake"][1],
            half_size=(0.045, 0.008, 0.07),
            stiffness=1500.0,
            damping=18.0,
        ),
        steering=SteeringConfig(
            position=tuple(hub),
            quaternion=_frame(axis, right),
            radius=radius,
            angle_limit=config.steering_angle_limit,
        ),
    )
    names = cockpit.names

    def mechanisms(spec: mujoco.MjSpec) -> mujoco.MjSpec:
        body_names = [body.name for body in spec.bodies if body.name]
        wheel = _find_body(spec, names.body("steering"))
        for side, sign in (("r", 1.0), ("l", -1.0)):
            cradle = wheel.add_body(
                name=f"cradle_{side}",
                pos=_local(wheel_rotation, hub, layout.hands[side]),
            )
            # Like a spinner knob, the cradle turns freely on its post so the
            # wheel's rotation does not tilt the plates against the hand.
            cradle.add_joint(
                name=f"cradle_{side}_spin",
                type=mujoco.mjtJoint.mjJNT_HINGE,
                axis=(0, 1, 0),
                limited=True,
                range=(-1.0, 1.0),
                stiffness=0.05,
                damping=0.02,
                armature=0.001,
                margin=0,
                ref=0,
                springref=0,
                frictionloss=0,
            )
            for plate, offset_sign in (("upper", 1.0), ("lower", -1.0)):
                gap = 0.026 + shifts.get(f"cradle_{side}_{plate}", 0.0)
                cradle.add_geom(
                    name=f"cradle_{side}_{plate}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(0.03, 0.05, 0.004),
                    pos=(0.0, 0.0, offset_sign * gap),
                    mass=0.05,
                    rgba=(0.75, 0.55, 0.2, 1),
                    contype=1,
                    conaffinity=1,
                )
            cradle.add_geom(
                name=f"cradle_{side}_post",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=(-sign * 0.02, 0.0, 0.0, -sign * 0.02, config.wheel_offset, 0.0),
                size=(0.006, 0.0, 0.0),
                mass=0.02,
                rgba=(0.4, 0.42, 0.44, 1),
                contype=0,
                conaffinity=0,
            )
        for name in body_names:
            if name != "world":
                spec.add_exclude(bodyname1=name, bodyname2=names.body("steering"))
        # Cradle plates bear on the metacarpals only; digits stay free to press.
        digits = ("firstmc", "proximal_thumb", "distal_thumb") + tuple(
            name
            for digit in range(2, 6)
            for name in (f"{digit}proxph", f"midph{digit}", f"distph{digit}")
        )
        for side in "rl":
            for name in digits:
                spec.add_exclude(bodyname1=f"{name}_{side}", bodyname2=f"cradle_{side}")
        for name, control in FINGER_CONTROLS.items():
            point, direction = layout.buttons[name]
            centre = point + (0.0025 + shifts.get(name, 0.0)) * direction
            palm_position, palm_rotation = layout.palms[control.palm]
            housing = _find_body(spec, control.palm).add_body(
                name=f"{name}_button_body",
                pos=_local(palm_rotation, palm_position, centre),
                quat=_local_quat(palm_rotation, _frame(direction, tangent)),
            )
            joint = housing.add_joint(
                name=f"{name}_button_joint",
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                axis=(0, 1, 0),
                limited=True,
                range=(0.0, config.button_travel),
                stiffness=100.0,
                damping=0.5,
                margin=0,
                ref=0,
                springref=0,
                armature=0.02,
                frictionloss=0,
            )
            joint.solref_limit = (0.004, 1.0)
            housing.add_geom(
                name=f"{name}_button_surface",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(0.011, 0.0025, 0.011),
                mass=0.02,
                rgba=(0.85, 0.2, 0.2, 1),
                contype=0,
                conaffinity=0,
            )
            housing.add_site(
                name=f"{name}_button_contact",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(0.0111, 0.0026, 0.0111),
                rgba=(0, 0, 0, 0),
            )
            spec.add_sensor(
                name=f"{name}_button_position",
                type=mujoco.mjtSensor.mjSENS_JOINTPOS,
                objtype=mujoco.mjtObj.mjOBJ_JOINT,
                objname=f"{name}_button_joint",
            )
            spec.add_sensor(
                name=f"{name}_button_touch",
                type=mujoco.mjtSensor.mjSENS_TOUCH,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                objname=f"{name}_button_contact",
            )
            for body in control.contact_bodies:
                for geom in _find_body(spec, body).geoms:
                    if geom.contype:
                        spec.add_pair(
                            geomname1=f"{name}_button_surface",
                            geomname2=geom.name,
                            condim=3,
                        )
        return spec

    seed = body_spec if body_spec is not None else _body_spec(config)
    builder = add_cockpit(ModelBuilder.from_spec(seed), cockpit)
    builder = builder.apply_transform(mechanisms)
    for interface in config.interfaces:
        builder = builder.apply_transform(interface.transform)
    model, _ = builder.build()
    return model, cockpit


_JOINT_QPOS_WIDTH = {
    int(mujoco.mjtJoint.mjJNT_FREE): 7,
    int(mujoco.mjtJoint.mjJNT_BALL): 4,
    int(mujoco.mjtJoint.mjJNT_SLIDE): 1,
    int(mujoco.mjtJoint.mjJNT_HINGE): 1,
}


def _copy_pose(
    source: mujoco.MjModel, qpos: np.ndarray, model: mujoco.MjModel, data: mujoco.MjData
) -> None:
    for index in range(source.njnt):
        width = _JOINT_QPOS_WIDTH[int(source.jnt_type[index])]
        src = int(source.jnt_qposadr[index])
        dst = int(model.jnt_qposadr[model.joint(source.joint(index).name).id])
        data.qpos[dst : dst + width] = qpos[src : src + width]


def _gap(
    model: mujoco.MjModel, data: mujoco.MjData, geom: str, bodies: tuple[str, ...]
) -> float:
    ids = {model.body(name).id for name in bodies}
    limb = [
        index
        for index in range(model.ngeom)
        if model.geom_bodyid[index] in ids and model.geom_contype[index]
    ]
    fromto = np.zeros(6)
    return min(
        mujoco.mj_geomDistance(model, data, model.geom(geom).id, other, 0.2, fromto)
        for other in limb
    )


_CRADLE_CONTACT_BODIES = ("secondmc", "thirdmc", "fourthmc", "fifthmc")


def _clearance_checks(model: mujoco.MjModel) -> dict[str, tuple[str, tuple[str, ...]]]:
    del model
    checks: dict[str, tuple[str, tuple[str, ...]]] = {
        "throttle": ("cockpit_throttle_surface", ("calcn_r", "toes_r")),
        "brake": ("cockpit_brake_surface", ("calcn_l", "toes_l")),
    }
    for side in "rl":
        hand = tuple(f"{name}_{side}" for name in _CRADLE_CONTACT_BODIES)
        for plate in ("upper", "lower"):
            checks[f"cradle_{side}_{plate}"] = (f"cradle_{side}_{plate}", hand)
    for name, control in FINGER_CONTROLS.items():
        checks[name] = (f"{name}_button_surface", control.contact_bodies)
    return checks


class FullBodyDriver:
    """Seated full-body driver whose muscles operate the composed cockpit.

    Build instances with :func:`build_fullbody_driver`. Call :meth:`reset`,
    then :meth:`advance` once per control period before ``CarlaBridge.step``.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        cockpit: CockpitConfig,
        config: FullBodyDriverConfig,
        rest: tuple[np.ndarray, np.ndarray],
        integrals: dict[str, float],
        gaps: dict[str, float],
    ) -> None:
        self.model = model
        self.cockpit = cockpit
        self.config = config
        self.data = mujoco.MjData(model)
        self.rest_qpos, self.rest_act = (array.copy() for array in rest)
        self.rest_integrals = dict(integrals)
        self.initial_gaps = dict(gaps)

        def sensor_adr(sensor_name: str) -> int:
            return int(model.sensor_adr[model.sensor(sensor_name).id])

        self.shifter = SequentialShifter(
            "gear_button_position",
            config.button_travel,
            config.max_gear,
            hold_samples=max(1, round(config.paddle_hold / config.control_dt)),
            sensor_adr=sensor_adr("gear_button_position"),
        )
        names = cockpit.names
        hold = max(1, round(config.switch_hold / config.control_dt))
        brake_adr = sensor_adr(names.brake_position)
        brake_threshold = 0.3 * cockpit.brake.travel

        def brake_pressed(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
            return float(data.sensordata[brake_adr]) > brake_threshold

        self.parking_brake = LatchingSwitch(
            "park_button_position",
            config.button_travel,
            hold_samples=hold,
            sensor_adr=sensor_adr("park_button_position"),
        )
        self.reverse_switch = LatchingSwitch(
            "reverse_button_position",
            config.button_travel,
            hold_samples=hold,
            interlock=brake_pressed if config.reverse_requires_brake else None,
            sensor_adr=sensor_adr("reverse_button_position"),
        )
        self.mapper = ControlMapper(
            model,
            (
                Binding(
                    "throttle",
                    SensorValue(names.throttle_position),
                    UnipolarCalibration(0, cockpit.throttle.travel, deadzone=0.02),
                ),
                Binding(
                    "brake",
                    SensorValue(names.brake_position),
                    UnipolarCalibration(0, cockpit.brake.travel, deadzone=0.02),
                ),
                Binding(
                    "steer",
                    SensorValue(names.steering_position),
                    BipolarCalibration(
                        -cockpit.steering.angle_limit,
                        0,
                        cockpit.steering.angle_limit,
                        deadzone=0.02,
                    ),
                ),
                Binding("hand_brake", CallbackSource(self.parking_brake.read)),
                Binding("reverse", CallbackSource(self.reverse_switch.read)),
                Binding("gear", CallbackSource(self.shifter.read_gear)),
                Binding("manual_gear_shift", CallbackSource(self.shifter.read_manual)),
            ),
            brake_priority=True,
        )
        self._reflexes = _reflexes(model, config)
        self._plan = _excitation_plan(model)
        self._substeps = round(config.control_dt / config.timestep)
        driving = {
            int(index)
            for _, agonists, antagonists in self._plan.groups
            for group in (agonists, antagonists)
            for index in group
        }
        for reflex in self._reflexes.values():
            driving.update(reflex.flexors + reflex.extensors)
        self._driving_muscles = sorted(driving)
        self._driving_muscle_ids: NDArray[np.intp] = np.asarray(
            self._driving_muscles, dtype=np.intp
        )
        self._loads = _body_loads(model, config)
        self._steering_dof = int(
            model.jnt_dofadr[model.joint(cockpit.names.steering_joint).id]
        )
        self.motion = AT_REST
        self._cached_motion: VehicleMotion | None = None
        self._lateral_accel = 0.0
        self._base_ctrl = np.zeros(model.nu, dtype=float)
        self._muscles = np.flatnonzero(
            model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE
        )
        self._fatigue_driving_ids = np.searchsorted(
            self._muscles, self._driving_muscle_ids
        )
        self._measurement_sensors = tuple(
            (key, sensor_adr(sensor_name))
            for key, sensor_name in (
                ("throttle_travel", names.throttle_position),
                ("brake_travel", names.brake_position),
                ("steering_travel", names.steering_position),
                ("throttle_contact_newtons", names.touch_sensor("throttle")),
                ("brake_contact_newtons", names.touch_sensor("brake")),
                *(
                    pair
                    for button in FINGER_CONTROLS
                    for pair in (
                        (f"{button}_button_travel", f"{button}_button_position"),
                        (f"{button}_button_contact_newtons", f"{button}_button_touch"),
                    )
                ),
            )
        )
        self._cradle_geom_slot = {
            int(model.geom(f"cradle_{side}_{plate}").id): slot
            for slot, (side, plate) in enumerate(
                (side, plate) for side in "rl" for plate in ("upper", "lower")
            )
        }
        self._contact_buf: NDArray[np.float64] = np.zeros(6, dtype=np.float64)
        self._expected_xfrc = np.zeros_like(self.data.xfrc_applied)
        self._expected_qfrc = np.zeros_like(self.data.qfrc_applied)
        self._noise: Any = None
        if config.motor_noise_signal or config.motor_noise_constant:
            from myosuite.terms.base_action import MotorNoiseCfg

            self._noise = MotorNoiseCfg(
                signal_dependent_std=config.motor_noise_signal,
                constant_std=config.motor_noise_constant,
            )
        self.fatigue: Any = None
        if config.fatigue:
            from myosuite.core.muscle_conditions import CumulativeFatigue

            self.fatigue = CumulativeFatigue(model, sex=config.fatigue_sex)
        self.np_random = np.random.default_rng()
        self.interfaces = tuple(
            interface.bind(model) for interface in config.interfaces
        )
        self._interface_reading: tuple[float, Any] | None = None
        self.reset()

    def reset(self, seed: int | None = None) -> mujoco.MjData:
        """Restore the settled pose and reflexes; release every latched switch.

        Args:
            seed: Seeds the motor-noise generator when given.
        """
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        if self.fatigue is not None:
            self.fatigue.reset(
                np.full(len(self._muscles), self.config.initial_fatigue)
                if self.config.initial_fatigue
                else None
            )
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.rest_qpos
        self.data.act[:] = self.rest_act
        mujoco.mj_forward(self.model, self.data)
        for side, reflex in self._reflexes.items():
            reflex.integral = self.rest_integrals[side]
        self.shifter.reset()
        self.parking_brake.reset()
        self.reverse_switch.reset()
        for runtime in self.interfaces:
            runtime.reset()
        self._interface_reading = None
        self.motion = AT_REST
        self._cached_motion = AT_REST
        self._lateral_accel = 0.0
        self._expected_xfrc.fill(0.0)
        self._expected_qfrc.fill(0.0)
        return self.data

    def set_vehicle_motion(self, motion: VehicleMotion) -> None:
        """Set the vehicle kinematics whose loads act during the next periods."""
        if not isinstance(motion, VehicleMotion):
            raise TypeError("motion must be a VehicleMotion")
        self.motion = motion

    def advance(self, intent: DriverIntent) -> None:
        """Apply one control period of muscle excitation.

        Only the driver's own vehicle loads may act: gravity and d'Alembert
        forces on body segments, and the steering-feel torque on the wheel.
        Any other applied force is rejected.
        """
        if not isinstance(intent, DriverIntent):
            raise TypeError("intent must be a DriverIntent")
        if not (
            np.array_equal(self.data.xfrc_applied, self._expected_xfrc)
            and np.array_equal(self.data.qfrc_applied, self._expected_qfrc)
        ):
            raise RuntimeError("External forces are forbidden for the muscle driver")
        setpoint_r = REST_ELBOW - intent.steer
        setpoint_l = REST_ELBOW + intent.steer
        reflex_r, reflex_l = self._reflexes["r"], self._reflexes["l"]
        levels = {
            "right_foot": intent.right_foot,
            "left_foot": intent.left_foot,
            "gear_finger": intent.gear_finger,
            "reverse_finger": intent.reverse_finger,
            "park_finger": intent.park_finger,
        }
        self._base_ctrl.fill(0.0)
        _excite_ctrl(self._plan, self._base_ctrl, self.config, levels)
        feel = 0.0
        if self.config.vehicle_loads:
            if self.motion is not self._cached_motion:
                self._cached_motion = self.motion
                self._lateral_accel = float(
                    self.motion.in_cockpit()["lateral_right_acceleration"][0]
                )
            feel = -self.config.steering_feel * self._lateral_accel
        normals = None
        if self._noise is not None:
            # One draw per muscle and control period, as in MyoSuite.
            normals = self.np_random.standard_normal((2, len(self._muscles)))
        dt = self.config.timestep
        has_condition = normals is not None or self.fatigue is not None
        loads = self._loads
        interfaces = self.interfaces
        steering_dof = self._steering_dof
        model, data = self.model, self.data
        for _ in range(self._substeps):
            np.copyto(data.ctrl, self._base_ctrl)
            reflex_r.apply(data, setpoint_r, dt)
            reflex_l.apply(data, setpoint_l, dt)
            if has_condition:
                self._condition(normals)
            if loads is not None:
                loads.apply(data, self.motion)
            data.qfrc_applied.fill(0.0)
            data.qfrc_applied[steering_dof] = feel
            for runtime in interfaces:
                runtime.apply(data)
            mujoco.mj_step(model, data)
        # Refresh derived state after the final integration for downstream sensing.
        mujoco.mj_forward(model, data)
        np.copyto(self._expected_xfrc, data.xfrc_applied)
        np.copyto(self._expected_qfrc, data.qfrc_applied)

    def interface_reading(self) -> Any:
        """Read the composed embodied-ui interfaces at the current time.

        Device state machines advance once per control period, so repeated
        calls at the same MuJoCo time return the same reading (a bridge hook
        and the environment may both ask). Returns ``None`` without
        interfaces.
        """
        if not self.interfaces:
            return None
        time = float(self.data.time)
        if self._interface_reading is None or self._interface_reading[0] != time:
            from embodied_ui import merge_readings

            reading = merge_readings(
                [runtime.read(self.data) for runtime in self.interfaces]
            )
            self._interface_reading = (time, reading)
        return self._interface_reading[1]

    def _condition(self, normals: np.ndarray | None) -> None:
        """Apply motor noise, then fatigue, to this physics step's excitations."""
        excitation = self.data.ctrl[self._muscles]
        if normals is not None:
            from myosuite.terms.base_action import motor_noise

            excitation = motor_noise(
                excitation,
                normals[0],
                normals[1],
                self._noise.signal_dependent_std,
                self._noise.constant_std,
                np,
            )
        if self.fatigue is not None:
            excitation = self.fatigue.step(
                np.asarray(excitation, dtype=float), dt=self.config.timestep
            )
        self.data.ctrl[self._muscles] = excitation

    def measurement(self) -> dict[str, float]:
        """Return mechanism travel, contact force and largest driving-muscle force."""
        sensordata = self.data.sensordata
        values = {key: float(sensordata[adr]) for key, adr in self._measurement_sensors}
        ncon = self.data.ncon
        if ncon:
            totals: NDArray[np.float64] = np.zeros((4, 3), dtype=np.float64)
            hit = False
            slot_map = self._cradle_geom_slot
            force = self._contact_buf
            for contact_index in range(ncon):
                contact = self.data.contact[contact_index]
                s1 = slot_map.get(int(contact.geom1))
                s2 = slot_map.get(int(contact.geom2))
                if s1 is not None or s2 is not None:
                    mujoco.mj_contactForce(self.model, self.data, contact_index, force)
                    hit = True
                    if s1 is not None:
                        totals[s1] += force[:3]
                    if s2 is not None and s2 != s1:
                        totals[s2] += force[:3]
            values["steering_contact_newtons"] = (
                float(np.sum(np.linalg.norm(totals, axis=1))) if hit else 0.0
            )
        else:
            values["steering_contact_newtons"] = 0.0
        # Posture-held trunk muscles carry passive force; report the muscles
        # that operate the controls (feet, elbows and button digits).
        values["largest_muscle_newtons"] = float(
            np.max(np.abs(self.data.actuator_force[self._driving_muscle_ids]))
        )
        if self.fatigue is not None:
            values["driving_fatigued_fraction"] = float(
                np.mean(self.fatigue.MF[self._fatigue_driving_ids])
            )
        return values

    def _contact_force(self, geom: str) -> np.ndarray:
        index = self.model.geom(geom).id
        total = np.zeros(3)
        force = self._contact_buf
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            if index in (int(contact.geom1), int(contact.geom2)):
                mujoco.mj_contactForce(self.model, self.data, contact_index, force)
                total += force[:3]
        return total


def build_fullbody_driver(
    config: FullBodyDriverConfig | None = None,
) -> FullBodyDriver:
    """Compose the seated full body, cockpit and finger buttons into one model.

    Requires MyoSuite's ``ModelBuilder`` and ``myo_sim`` with ``myofullbody``.
    The body first settles in its seated posture; mechanisms are then placed
    from its kinematics and fingertip paths, and moved along their travel
    axes until each is ``config.clearance`` from its limb.

    Args:
        config: Mechanics and timing; defaults to ``FullBodyDriverConfig()``.

    Returns:
        A driver at its settled rest pose with all controls released.
    """
    config = config if config is not None else FullBodyDriverConfig()
    if not isinstance(config, FullBodyDriverConfig):
        raise TypeError("config must be a FullBodyDriverConfig")
    body_spec = _body_spec(config)
    body = _compile(body_spec)
    rest, integrals = _settle(body, config)
    layout = _layout(body, rest, config, integrals)
    checks = _clearance_checks(body)
    shifts = {key: 0.0 for key in checks}
    gaps: dict[str, float] = {}
    for iteration in range(3):
        model, cockpit = _build(config, layout, shifts, body_spec)
        data = mujoco.MjData(model)
        _copy_pose(body, rest.qpos, model, data)
        mujoco.mj_forward(model, data)
        gaps = {key: _gap(model, data, *check) for key, check in checks.items()}
        if iteration < 2:
            # Buttons stay on the traced fingertip path; only pedals and
            # cradle plates are moved along their axes to the clearance.
            for key, gap in gaps.items():
                if key not in FINGER_CONTROLS:
                    shifts[key] += config.clearance - gap
    act = np.zeros(model.na)
    for index in range(body.nu):
        act[model.actuator(body.actuator(index).name).id] = rest.act[index]
    return FullBodyDriver(
        model, cockpit, config, (data.qpos.copy(), act), integrals, gaps
    )


def summary(driver: FullBodyDriver) -> dict[str, Any]:
    """Return model sizes and initial clearances for evidence reports."""
    model = driver.model
    return {
        "body": "myo_sim:myofullbody",
        "muscles": int(
            np.count_nonzero(model.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE)
        ),
        "nq": int(model.nq),
        "timestep": float(model.opt.timestep),
        "control_dt": driver.config.control_dt,
        "initial_gaps_metres": dict(driver.initial_gaps),
        "config": {
            key: (
                [interface.to_manifest() for interface in value]
                if key == "interfaces"
                else value
            )
            for key, value in vars(replace(driver.config)).items()
            if not key.startswith("_")
        },
    }
