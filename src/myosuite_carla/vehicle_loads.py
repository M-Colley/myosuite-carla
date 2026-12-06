"""Vehicle-motion loads on a seated MuJoCo body, from CARLA telemetry.

The cockpit model is fixed in the vehicle, so MuJoCo's world frame is the
vehicle frame: x points to the driver's left, y backwards and z up. In that
non-inertial frame each body segment of mass m with centre of mass r (from the
vehicle reference point) carries the d'Alembert load

    F = m (g - a - alpha x r - omega x (omega x r)),

where g is gravity, a the vehicle reference point's acceleration, omega and
alpha the vehicle's angular velocity and acceleration, all expressed in the
vehicle frame. Coriolis forces and segment rotational inertia are neglected.

CARLA reports world-frame vectors in Unreal Engine's left-handed frame (x
forward, y right, z up) with rotations as (pitch, yaw, roll) in degrees and
angular velocity in degrees per second. These helpers convert them; nothing
here imports CARLA.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

GRAVITY = 9.81
Vector = tuple[float, float, float]


def _vector(value: Sequence[float], name: str) -> Vector:
    if len(value) != 3:
        raise ValueError(f"{name} must have three components")
    if any(isinstance(component, bool) for component in value):
        raise ValueError(f"{name} components must be real numbers")
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name} must be finite")
    return result  # type: ignore[return-value]


def carla_axes(rotation: Sequence[float]) -> NDArray[np.float64]:
    """Return the vehicle's forward, right and up unit vectors in CARLA's world.

    Args:
        rotation: ``(pitch, yaw, roll)`` in degrees, Unreal Engine convention.

    Returns:
        A 3x3 array whose rows are the forward, right and up axes.
    """
    pitch, yaw, roll = (math.radians(angle) for angle in _vector(rotation, "rotation"))
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array(
        [
            [cp * cy, cp * sy, sp],
            [sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp],
            [-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp],
        ]
    )


def carla_vector_to_cockpit(vector: Sequence[float]) -> NDArray[np.float64]:
    """Map a vehicle-frame (forward, right, up) vector to the cockpit frame."""
    forward, right, up = _vector(vector, "vector")
    return np.array([-right, -forward, up])


def carla_rate_to_cockpit(rate: Sequence[float]) -> NDArray[np.float64]:
    """Map a vehicle-frame left-handed angular rate to the right-handed cockpit.

    A left-handed rate (about forward, right, up) becomes (-f, r, -u) about
    (forward, left, up) because pseudovectors change sign under the handedness
    flip, then (left, -forward, up) components in the cockpit frame.
    """
    forward, right, up = _vector(rate, "rate")
    return np.array([right, forward, -up])


def _cockpit_to_flu(vec: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rotate right-handed cockpit ``(left, backward, up)`` vectors to ``FLU``."""
    return np.stack((-vec[..., 1], vec[..., 0], vec[..., 2]), axis=-1)


@dataclass(frozen=True)
class VehicleMotion:
    """Vehicle kinematics for one control period, in CARLA's world frame.

    Args:
        acceleration: Reference-point acceleration in m/s^2.
        angular_velocity: Angular velocity in degrees per second.
        rotation: ``(pitch, yaw, roll)`` in degrees.
        angular_acceleration: Angular acceleration in degrees per second^2.
    """

    acceleration: Vector = (0.0, 0.0, 0.0)
    angular_velocity: Vector = (0.0, 0.0, 0.0)
    rotation: Vector = (0.0, 0.0, 0.0)
    angular_acceleration: Vector = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        for name in (
            "acceleration",
            "angular_velocity",
            "rotation",
            "angular_acceleration",
        ):
            object.__setattr__(self, name, _vector(getattr(self, name), name))

    @classmethod
    def from_telemetry(
        cls, telemetry: Any, previous: Any | None = None, dt: float | None = None
    ) -> VehicleMotion:
        """Build motion from a ``VehicleTelemetry``; differentiate the rate if given."""
        alpha: Vector = (0.0, 0.0, 0.0)
        if previous is not None:
            if dt is None or not dt > 0:
                raise ValueError("dt must be positive when previous telemetry is given")
            alpha = tuple(  # type: ignore[assignment]
                (now - before) / dt
                for now, before in zip(
                    telemetry.angular_velocity, previous.angular_velocity
                )
            )
        return cls(
            acceleration=telemetry.acceleration,
            angular_velocity=telemetry.angular_velocity,
            rotation=telemetry.rotation,
            angular_acceleration=alpha,
        )

    def in_cockpit(self) -> dict[str, NDArray[np.float64]]:
        """Return gravity, acceleration, rate (rad/s) and rate change in the cockpit."""
        axes = carla_axes(self.rotation)
        grav = axes[:, 2] * (-GRAVITY)
        acc = axes @ np.asarray(self.acceleration, dtype=float)
        omega = axes @ np.asarray(self.angular_velocity, dtype=float)
        alpha = axes @ np.asarray(self.angular_acceleration, dtype=float)
        return {
            "gravity": np.array([-grav[1], -grav[0], grav[2]], dtype=float),
            "acceleration": np.array([-acc[1], -acc[0], acc[2]], dtype=float),
            "angular_velocity": np.radians(
                np.array([omega[1], omega[0], -omega[2]], dtype=float)
            ),
            "angular_acceleration": np.radians(
                np.array([alpha[1], alpha[0], -alpha[2]], dtype=float)
            ),
            "lateral_right_acceleration": np.array([acc[1]], dtype=float),
        }

    def acceleration_at(
        self,
        offset: Sequence[float],
        *,
        relative_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        relative_acceleration: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> NDArray[np.float64]:
        """Return inertial point acceleration expressed in cockpit axes.

        Args:
            offset: Vector from the vehicle reference point to the point, m.
            relative_velocity: Point velocity relative to the cockpit, m/s.
            relative_acceleration: Point acceleration relative to the cockpit,
                m/s^2. All three inputs use the rotating cockpit axes.

        Tangential, centripetal and Coriolis acceleration are included. Gravity
        is separate from this kinematic acceleration.
        """
        frame = self.in_cockpit()
        r = np.asarray(_vector(offset, "offset"))
        velocity = np.asarray(_vector(relative_velocity, "relative_velocity"))
        acceleration = np.asarray(
            _vector(relative_acceleration, "relative_acceleration")
        )
        omega, alpha = frame["angular_velocity"], frame["angular_acceleration"]
        return np.asarray(
            frame["acceleration"]
            + np.cross(alpha, r)
            + np.cross(omega, np.cross(omega, r))
            + 2.0 * np.cross(omega, velocity)
            + acceleration
        )

    def as_base_kinematics_dict(
        self, *, frame: str = "cockpit"
    ) -> dict[str, NDArray[np.float64]]:
        """Return ``lin_acc``, ``ang_vel`` and ``ang_acc`` in ``cockpit`` or ``flu``."""
        if frame not in ("cockpit", "flu"):
            raise ValueError(f"frame must be 'cockpit' or 'flu', got {frame!r}")
        cockpit = self.in_cockpit()
        lin = cockpit["acceleration"].astype(np.float64, copy=True)
        omega = cockpit["angular_velocity"].astype(np.float64, copy=True)
        alpha = cockpit["angular_acceleration"].astype(np.float64, copy=True)
        if frame == "flu":
            lin = _cockpit_to_flu(lin)
            omega = _cockpit_to_flu(omega)
            alpha = _cockpit_to_flu(alpha)
        return {"lin_acc": lin, "ang_vel": omega, "ang_acc": alpha}


def motions_to_base_profile_kwargs(
    motions: Sequence[VehicleMotion],
    *,
    dt: float | None = None,
    times: Sequence[float] | None = None,
    frame: str = "cockpit",
    derive_ang_acc: bool = True,
) -> dict[str, NDArray[np.float64]]:
    """Convert ``VehicleMotion`` samples to ``RecordedBaseProfile`` keyword arrays.

    Args:
        motions: At least two sequential ``VehicleMotion`` samples.
        dt: Uniform sample interval in seconds (used when ``times`` is ``None``).
        times: Explicit strictly increasing timestamps in seconds.
        frame: Output axis convention, ``'cockpit'`` or ``'flu'``.
        derive_ang_acc: Differentiate ``ang_vel`` when all explicit ``ang_acc``
            samples are zero.

    Returns:
        Dictionary with ``times``, ``lin_acc``, ``ang_vel`` and ``ang_acc``.
    """
    if len(motions) < 2:
        raise ValueError("motions must contain at least 2 samples")
    if frame not in ("cockpit", "flu"):
        raise ValueError(f"frame must be 'cockpit' or 'flu', got {frame!r}")
    if (dt is None) == (times is None):
        raise ValueError("Specify exactly one of dt or times")

    t_arr: NDArray[np.float64]
    if times is not None:
        t_arr = np.asarray(times, dtype=np.float64)
        if t_arr.shape != (len(motions),) or not np.all(np.isfinite(t_arr)):
            raise ValueError("times must be a finite 1D array matching len(motions)")
        if np.any(np.diff(t_arr) <= 0.0):
            raise ValueError("times must be strictly increasing")
        t_arr = t_arr - float(t_arr[0])
    else:
        assert dt is not None
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError("dt must be finite and positive")
        t_arr = np.arange(len(motions), dtype=np.float64) * float(dt)

    converted = [m.as_base_kinematics_dict(frame=frame) for m in motions]
    lin_acc = np.stack([c["lin_acc"] for c in converted], axis=0)
    ang_vel = np.stack([c["ang_vel"] for c in converted], axis=0)
    ang_acc = np.stack([c["ang_acc"] for c in converted], axis=0)

    if derive_ang_acc and not np.any(ang_acc) and np.any(np.diff(ang_vel, axis=0)):
        ang_acc = np.asarray(np.gradient(ang_vel, t_arr, axis=0), dtype=np.float64)

    return {
        "times": t_arr,
        "lin_acc": lin_acc,
        "ang_vel": ang_vel,
        "ang_acc": ang_acc,
    }


class InertialLoads:
    """Compute per-body d'Alembert forces for selected bodies of a model.

    Args:
        model: Compiled model whose world frame is the vehicle frame.
        bodies: Body ids that carry loads (typically the human, not mechanisms).
        origin: Vehicle reference point in the model's world frame, metres.
    """

    def __init__(
        self, model: mujoco.MjModel, bodies: Sequence[int], origin: Sequence[float]
    ) -> None:
        self.bodies: NDArray[np.int_] = np.asarray(
            sorted(set(int(body) for body in bodies)), dtype=int
        )
        self.mass = np.asarray(model.body_mass[self.bodies], dtype=float)
        self.origin: NDArray[np.float64] = np.asarray(
            _vector(origin, "origin"), dtype=float
        )
        self._motion: VehicleMotion | None = None
        self._frame: dict[str, NDArray[np.float64]] = {}
        self._static_forces: NDArray[np.float64] | None = None

    def _forces_view(
        self, data: mujoco.MjData, motion: VehicleMotion
    ) -> NDArray[np.float64]:
        # Motion is constant over a control period; convert it once per motion.
        if motion is not self._motion:
            frame = motion.in_cockpit()
            self._motion, self._frame = motion, frame
            omega, alpha = frame["angular_velocity"], frame["angular_acceleration"]
            specific = frame["gravity"] - frame["acceleration"]
            if np.any(omega) or np.any(alpha):
                self._static_forces = None
            else:
                self._static_forces = np.asarray(self.mass[:, None] * specific)
        if self._static_forces is not None:
            return self._static_forces
        frame = self._frame
        omega, alpha = frame["angular_velocity"], frame["angular_acceleration"]
        specific = frame["gravity"] - frame["acceleration"]
        r = np.asarray(data.xipos[self.bodies]) - self.origin
        rotational = np.cross(alpha, r) + np.cross(omega, np.cross(omega, r))
        return np.asarray(self.mass[:, None] * (specific - rotational))

    def forces(self, data: mujoco.MjData, motion: VehicleMotion) -> NDArray[np.float64]:
        """Return the (len(bodies), 3) world-frame forces at each centre of mass."""
        forces = self._forces_view(data, motion)
        return forces.copy() if self._static_forces is not None else forces

    def apply(self, data: mujoco.MjData, motion: VehicleMotion) -> None:
        """Write the forces into ``data.xfrc_applied``; other bodies are zeroed."""
        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[self.bodies, :3] = self._forces_view(data, motion)
