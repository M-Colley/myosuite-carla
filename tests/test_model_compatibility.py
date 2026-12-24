"""Preserve native hand mechanics when seating and pruning MyoSuite models."""

from __future__ import annotations

import sys
import warnings
from types import ModuleType
from typing import Any

import numpy as np
import pytest


@pytest.fixture(scope="module")
def source_model() -> Any:
    pytest.importorskip("myosuite.core.model_builder")
    myo_sim = pytest.importorskip("myo_sim")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Attaching a spec with an empty prefix.*",
            category=UserWarning,
        )
        return myo_sim.load_spec("myofullbody").compile()


@pytest.fixture(scope="module", params=[False, True], ids=["complete", "pruned"])
def seated_model(request: pytest.FixtureRequest, source_model: Any) -> Any:
    from myosuite_carla.fullbody import FullBodyDriverConfig, _body_spec

    config = FullBodyDriverConfig.fast() if request.param else FullBodyDriverConfig()
    return _body_spec(config).compile(), bool(request.param)


def _joint_constraints(model: Any, joints: set[str]) -> dict[str, tuple[Any, ...]]:
    import mujoco

    constraints = {}
    for index in range(model.neq):
        if int(model.eq_type[index]) != int(mujoco.mjtEq.mjEQ_JOINT):
            continue
        first, second = (
            model.joint(int(joint)).name if joint >= 0 else None
            for joint in (model.eq_obj1id[index], model.eq_obj2id[index])
        )
        if first in joints or second in joints:
            constraints[model.equality(index).name] = (
                first,
                second,
                bool(model.eq_active0[index]),
                *model.eq_data[index],
            )
    return constraints


def test_internal_tendon_nodes_keep_their_native_mobility(
    source_model: Any, seated_model: Any
) -> None:
    model, _ = seated_model
    source_nodes = {
        source_model.joint(i).name
        for i in range(source_model.njnt)
        if source_model.joint(i).name.startswith("node_")
    }
    assert {
        model.joint(i).name
        for i in range(model.njnt)
        if model.joint(i).name.startswith("node_")
    } == source_nodes
    assert _joint_constraints(model, source_nodes) == _joint_constraints(
        source_model, source_nodes
    )
    for name in source_nodes:
        current, original = model.joint(name).id, source_model.joint(name).id
        assert model.jnt_type[current] == source_model.jnt_type[original]
        assert model.jnt_limited[current] == source_model.jnt_limited[original]
        np.testing.assert_array_equal(
            model.jnt_range[current], source_model.jnt_range[original]
        )


def test_cupping_joints_keep_their_native_ranges_and_couplings(
    source_model: Any, seated_model: Any
) -> None:
    model, _ = seated_model
    cupping = {
        source_model.joint(i).name
        for i in range(source_model.njnt)
        if source_model.joint(i).name.startswith(("cmc4_", "cmc5_"))
    }
    assert _joint_constraints(model, cupping) == _joint_constraints(
        source_model, cupping
    )
    for name in cupping:
        current, original = model.joint(name).id, source_model.joint(name).id
        assert model.jnt_limited[current] == source_model.jnt_limited[original]
        np.testing.assert_array_equal(
            model.jnt_range[current], source_model.jnt_range[original]
        )


def test_tendon_constraints_survive_muscle_pruning(
    source_model: Any, seated_model: Any
) -> None:
    import mujoco

    model, _ = seated_model
    for original in range(source_model.neq):
        if int(source_model.eq_type[original]) != int(mujoco.mjtEq.mjEQ_TENDON):
            continue
        current = model.equality(source_model.equality(original).name).id
        assert int(model.eq_type[current]) == int(mujoco.mjtEq.mjEQ_TENDON)
        assert model.eq_active0[current] == source_model.eq_active0[original]
        for field in ("eq_obj1id", "eq_obj2id"):
            old_id = int(getattr(source_model, field)[original])
            new_id = int(getattr(model, field)[current])
            old_name = source_model.tendon(old_id).name if old_id >= 0 else None
            new_name = model.tendon(new_id).name if new_id >= 0 else None
            assert new_name == old_name
        np.testing.assert_array_equal(
            model.eq_data[current], source_model.eq_data[original]
        )


def test_seated_body_compiles_and_advances_with_native_muscle_state(
    source_model: Any, seated_model: Any
) -> None:
    import mujoco
    import myo_sim

    model, pruned = seated_model
    assert 0 < model.nu <= source_model.nu
    assert (model.nu < source_model.nu) == pruned
    assert np.all(model.actuator_dyntype == int(mujoco.mjtDyn.mjDYN_MUSCLE))
    aliases = getattr(myo_sim, "actuator_aliases", dict)()
    names = {model.actuator(i).name for i in range(model.nu)}
    assert {"BIClong_r", "FDP2_l"} <= names
    native = {aliases.get(name, name) for name in names}
    assert len(native) == model.nu
    assert native <= {source_model.actuator(i).name for i in range(source_model.nu)}
    data = mujoco.MjData(model)
    for _ in range(5):
        mujoco.mj_step(model, data)
    for name in ("qpos", "qvel", "qacc", "act", "actuator_force", "ten_length"):
        assert np.all(np.isfinite(getattr(data, name))), name
    assert data.time == pytest.approx(5 * model.opt.timestep)


def test_posture_locks_respect_nonzero_qpos0_and_nonscalar_joints(
    source_model: Any, seated_model: Any
) -> None:
    import mujoco
    from myosuite.core.model_builder import ModelBuilder

    from myosuite_carla.fullbody import (
        FREE_JOINT_PREFIXES,
        FullBodyDriverConfig,
        _body_spec,
        _posture,
    )

    assert ModelBuilder is not None
    model, _ = seated_model
    scalar = {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}
    expected = _posture(FullBodyDriverConfig(), source_model)
    seated_names = {model.joint(i).name for i in range(model.njnt)}
    for index in range(source_model.njnt):
        name = source_model.joint(index).name
        if int(source_model.jnt_type[index]) not in scalar and not name.startswith(
            FREE_JOINT_PREFIXES
        ):
            assert name not in seated_names
    for eq_index in range(model.neq):
        eq_name = model.equality(eq_index).name
        if not eq_name.startswith("seat_"):
            continue
        joint_id = int(model.eq_obj1id[eq_index])
        joint_name = model.joint(joint_id).name
        q0 = float(model.qpos0[model.jnt_qposadr[joint_id]])
        target = expected.get(joint_name, q0)
        assert q0 + float(model.eq_data[eq_index, 0]) == pytest.approx(
            target, abs=1e-12
        )
    ball_joints = [
        source_model.joint(i).name
        for i in range(source_model.njnt)
        if int(source_model.jnt_type[i]) == int(mujoco.mjtJoint.mjJNT_BALL)
    ]
    if ball_joints:
        with pytest.raises(ValueError, match="scalar"):
            _body_spec(FullBodyDriverConfig(posture=((ball_joints[0], 0.1),)))


def test_copy_pose_preserves_multislot_joint_quaternions() -> None:
    import mujoco

    from myosuite_carla.fullbody import _copy_pose

    source = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        '<body name="root"><freejoint name="free_jnt"/><geom size="0.05" mass="1"/>'
        '<body name="arm"><joint name="ball_jnt" type="ball"/>'
        '<geom size="0.05" mass="1"/>'
        '<body name="forearm"><joint name="slide_jnt" type="slide" axis="1 0 0"/>'
        '<joint name="hinge_jnt" type="hinge" axis="0 0 1"/>'
        '<geom size="0.05" mass="1"/></body></body></body>'
        "</worldbody></mujoco>"
    )
    target = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        '<body name="pedal"><joint name="pedal_jnt" type="slide" axis="0 1 0"/>'
        '<geom size="0.05" mass="1"/></body>'
        '<body name="root"><freejoint name="free_jnt"/><geom size="0.05" mass="1"/>'
        '<body name="arm"><joint name="ball_jnt" type="ball"/>'
        '<geom size="0.05" mass="1"/>'
        '<body name="forearm"><joint name="slide_jnt" type="slide" axis="1 0 0"/>'
        '<joint name="hinge_jnt" type="hinge" axis="0 0 1"/>'
        '<geom size="0.05" mass="1"/></body></body></body>'
        "</worldbody></mujoco>"
    )
    qpos = np.array(
        [0.1, -0.2, 0.3, 0.5, 0.5, -0.5, 0.5, 0.6, 0.0, -0.8, 0.0, 0.04, -0.35]
    )
    data = mujoco.MjData(target)
    data.qpos[0] = 0.02
    _copy_pose(source, qpos, target, data)
    assert data.qpos[0] == pytest.approx(0.02)
    np.testing.assert_allclose(data.qpos[1:], qpos, atol=1e-15)


@pytest.mark.parametrize(
    ("version_str", "accepted"),
    [
        ("0.2.3", False),
        ("0.2.5", False),
        ("invalid", False),
        ("0.3.0.dev0", True),
        ("0.3.0", True),
        ("0.4.1", True),
        ("1.0.0", True),
    ],
)
def test_runtime_guard_rejects_myo_sim_older_than_03(
    monkeypatch: pytest.MonkeyPatch, version_str: str, accepted: bool
) -> None:
    from myosuite_carla._myo_sim import check_myo_sim_module, require_myo_sim
    from myosuite_carla.fullbody import _load_raw_body_spec

    fake = ModuleType("myo_sim")
    fake.__version__ = version_str
    fake.holzbaur_to_gh_quat = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    if accepted:
        assert check_myo_sim_module(fake) is fake
    else:
        with pytest.raises(RuntimeError, match="myo-sim >= 0.3.0"):
            check_myo_sim_module(fake)
        monkeypatch.setitem(sys.modules, "myo_sim", fake)
        with pytest.raises(RuntimeError, match="myo-sim >= 0.3.0"):
            require_myo_sim()
        with pytest.raises(RuntimeError, match="myo-sim >= 0.3.0"):
            _load_raw_body_spec()


def test_runtime_guard_names_the_missing_glenohumeral_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from myosuite_carla import _myo_sim

    release = ModuleType("myo_sim")
    release.__version__ = "0.3.0"
    monkeypatch.setattr(_myo_sim.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="gh_kinematics"):
        _myo_sim.check_myo_sim_module(release)


def test_glenohumeral_shoulder_posture_override_rotates_humerus(
    source_model: Any,
) -> None:
    import mujoco

    from myosuite_carla.fullbody import FullBodyDriverConfig, _body_spec

    default_model = _body_spec(FullBodyDriverConfig()).compile()
    raised_model = _body_spec(
        FullBodyDriverConfig(
            posture=(("shoulder_elv_r", 0.95), ("shoulder_elv_l", 0.95))
        )
    ).compile()
    default_data = mujoco.MjData(default_model)
    raised_data = mujoco.MjData(raised_model)
    mujoco.mj_kinematics(default_model, default_data)
    mujoco.mj_kinematics(raised_model, raised_data)
    for side in ("r", "l"):
        ulna_default = default_data.xpos[default_model.body(f"ulna_{side}").id]
        ulna_raised = raised_data.xpos[raised_model.body(f"ulna_{side}").id]
        assert np.linalg.norm(ulna_raised - ulna_default) > 0.03
