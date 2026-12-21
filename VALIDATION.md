# Validation record

## Seated driver muscle names on 2026-12-21

The seated driver failed during initialization when the model used renamed muscle actuators. The first missing lookup was `BIClong_r`. The bridge now uses the model package's source name mapping before it builds the muscle groups. This preserves the labels used by reflexes, strength patterns and recordings. The complete and pruned models retained a unique native actuator for each mapped label.

The following command produced one failure, five setup errors and 36 passes on `2220b52`. All 42 checks passed with the mapping on Windows 11 using Python 3.12.13, MuJoCo 3.17.0 and MyoSuite development revision `98837855`.

```shell
python -m pytest -q tests/test_fullbody.py::test_one_full_body_model_contains_every_mechanism tests/test_model_compatibility.py tests/test_conditions.py --tb=short --disable-warnings
```

## Live embodied following on 2026-11-18

The combined embodied human source completed a 12 s following and braking episode on CARLA 1.0. The 114 muscle body executed 600 fixed steps at 50 Hz. The lead began braking at 4 s with a deceleration of 2.5 m/s². The minimum bumper gap was 2.247 m. The maximum absolute lane offset was 0.101 m. The maximum difference between commanded and applied control was 0.00000000745. CARLA reported zero collision contacts. All test actors were removed and the world settings were restored. [Summary and recording checksums](evidence/carla-1.0-embodied-following-2026-11-18/summary.json)

The episode used the official CARLA 1.0 Windows package and its matching 1.0 client. The map was `Town10HD_Opt`, spawn 80. The human checkout combined the head kinematics and empirical evaluation branches at `03d1ec1`. The live controller used the inverse derived from the frozen CARLA 1.0 Nissan Patrol fit. Its configured delay was 0.04 s and its steady observation history lag was 0.02 s. The live test was an engineering check with a scripted lead vehicle. [Full telemetry and configuration](evidence/carla-1.0-embodied-following-2026-11-18/recordings.zip)

The live source record captured changes in both worktrees. The archived recorder and all 24 bridge source files match the subsequent bridge commit. Of the 69 human files, 66 match the final combined source exactly. Three modules changed during subsequent development of the offline calibration tools. The live recorder uses the unchanged human driver and sensing modules. Both release and development environments passed 626 offline bridge tests and skipped six optional or disabled tests. Ruff, mypy and the distribution builds passed. [Source comparison](evidence/carla-1.0-embodied-following-2026-11-18/provenance.json) [Release suite](evidence/carla-1.0-embodied-following-2026-11-18/bridge-tests-0.txt) [Development suite](evidence/carla-1.0-embodied-following-2026-11-18/bridge-tests-1.txt)

```powershell
python examples/record_embodied_human.py --human-repo PATH --scenario lead_brake --fast --seconds 12 --task none --seed 42 --spawn 80 --reflex-config reflex-c3.json --telemetry-only --record live-following-recording --output live-following.mp4
```

## Revised MyoSim model on 2026-11-18

The driver builds and operates the cockpit with the revised full body from `myo_sim` PR 147. It resolves the renamed elbow and finger actuators, including both heads of the first dorsal interosseous. It preserves the native motion and constraints of the 14 internal tendon node joints and four CMC4 and CMC5 joints. Pruning retains muscles whose tendons participate in an equality constraint. [Model proposal](https://github.com/MyoHub/myo_sim/pull/147), [model anatomy and names](https://github.com/fl0fischer/myo_sim/blob/dd8663bbd5af22dc49c6c38b958e0288eaeafde5/myo_sim/models/arm/README.md).

The proposed model has 510 actuators in the complete driver and 130 in the fast driver. Clearance fitting uses the revised hand's metacarpal contact surfaces for the four cradle plates. All four gaps reach 1.5 mm in both modes. Offline sequences verified pedal actuation, steering in both directions, return to rest, reverse selection with the brake interlock, parking brake toggles and sequential shifting. A comparison with bridge PR 2 (`ac6b1a91`) on model version 0.2.5 reproduced the rest poses, initial gaps and all 60 sampled outputs exactly in both modes. [Proposed model clearances](evidence/myosim03/proposed-geometry.json), [control comparison](evidence/myosim03/released-control-parity.json).

The bridge suite passed 539 tests on each of three stacks. MyoSuite 3.1.0 and MyoSuite development ran with the released model. MyoSuite development also ran with the proposed model. Each stack skipped 11 optional tests. The bridge PR 2 baseline passed 531 tests. Eight new tests per stack verify joint and tendon constraints, model compilation and actual actuator pruning. The fatigue test checks the configured initial state at reset and tests recovery and reduced pedal travel during the press. [Release JUnit](evidence/myosim03/bridge-release.xml), [development JUnit](evidence/myosim03/bridge-dev.xml), [proposed model JUnit](evidence/myosim03/bridge-proposed.xml), [released model environments](evidence/myosim03/bridge-release-dev-environments.json), [proposed model environment](evidence/myosim03/proposed-environment.json).

The candidate used MyoSuite development commit `fc0892c9c3a82163c4219dc9c5b6ba76ffd0fd04` and model commit `dd8663bbd5af22dc49c6c38b958e0288eaeafde5`. We applied the [MuJoCo constraints](constraints/myosuite-3.1.txt) on Windows with Python 3.12.13 and MuJoCo 3.17.0. CI checks the proposed model's actuator and joint identities and runs the native physics and driving tests. Hosted execution and live CARLA behavior for the proposed model remain unverified. [CI configuration](.github/workflows/ci.yml).

## CARLA 1.0 Nissan Patrol calibration on 2026-11-18

The explicit `carla_1_0_nissan_patrol()` preset met every predefined acceptance check on three final CARLA 1.0 batches. These batches retained 132 of 141 trials. Each seed met its coverage threshold in all eight manoeuvre families. The following values give equal weight to families within each seed and to the three seeds. [Test report](evidence/carla-1.0-vehicle-calibration-2026-11-17/test-report.json) [Figures](evidence/carla-1.0-vehicle-calibration-2026-11-17/figures)

| Metric | CARLA 0.10 preset | CARLA 1.0 preset |
| --- | ---: | ---: |
| Primary error | 0.51886 | 0.31086 |
| Speed RMSE (m/s) | 0.53673 | 0.46375 |
| Yaw rate RMSE (°/s) | 2.83379 | 1.21440 |
| Final position error (m) | 3.37796 | 2.81573 |

The primary error fell 40.1%. The mean paired change was −0.20800 (95% seed batch percentile bootstrap interval [−0.22406, −0.18333], 5,000 resamples). Seven families improved. Launch error rose from 0.51742 to 0.60639 and remained below its predefined limit of 0.65678. Three seed batches provide pilot evidence for the Nissan Patrol on `Town10HD_Opt`. The training data represent steering primarily at 1.34 to 11.07 m/s (5th to 95th percentiles). Peak reverse throttle in training was 0.572. Further data would be required to estimate errors at higher steering speeds or reverse throttle. [Protocol and results](evidence/carla-1.0-vehicle-calibration-2026-11-17/README.md)

The collector used the official Windows shipping package and its matching Python wheel. Client and server both reported `1.0`. The vendor package identifies CARLA commit `1ad2c15c9280aa10abc985e90ac5b1e6d8ac46d5`. The launcher used `-nullrhi -nosound -unattended -notrace -carla-rpc-port=2000`. The collector used a 0.02 s fixed step. The final cleanup restored asynchronous mode and removed the vehicle and collision sensor. The experiment server was stopped after verifying that state. [Runtime identity](evidence/carla-1.0-myosuite-3.1-2026-11-17) [Commands](evidence/carla-1.0-vehicle-calibration-2026-11-17/README.md#reproduction) [Cleanup](evidence/carla-1.0-vehicle-calibration-2026-11-17/checks/after-test-world.json)

Validation seed 21 failed steering hold coverage before fitting. Reserve seed 22 replaced the whole batch under the published amendment. The selected parameters were published before final test collection in commit `74b5889454852708f24c312a98b01dd8fd58b497`. An RPC error interrupted test seed 31. The whole seed was replayed on the same package. Its first 35 trial programmes matched the interrupted prefix exactly. Both original and recovered recordings are available with file checksums. [Design amendment](evidence/carla-1.0-vehicle-calibration-2026-11-17/design-v2.json) [Test recovery](evidence/carla-1.0-vehicle-calibration-2026-11-17/test-recovery.md)

MyoSuite 3.1.0 and dev commit `c93329ec64bc8b544d0b3427bba6766377c3528e` each passed 616 offline tests on the frozen selection commit. Each suite had six skips for optional dependencies and disabled live tests. Both environments completed the scripted physical following check with the accepted vehicle, the 114 muscle body and a matching acceleration inverse. The check used two 2 s episodes per environment. Human controller parameters require a separate empirical comparison. [Release suite](evidence/carla-1.0-vehicle-calibration-2026-11-17/checks/full-calibration-0.txt) [Development suite](evidence/carla-1.0-vehicle-calibration-2026-11-17/checks/full-calibration-1.txt) [Embodied human checks](evidence/carla-1.0-vehicle-calibration-2026-11-17/README.md#recorded-data)

## High speed CARLA 1.0 longitudinal follow up on 2026-11-18

The bounded longitudinal correction passed all predefined checks on 36 fresh Nissan Patrol trials in Town12. The trials combined speed targets of 17, 19.5 and 22 m/s with two throttle and two service brake levels. Mean speed RMSE fell from 1.830 to 1.192 m/s. Mean final position error fell from 14.576 to 9.956 m. The 95th percentile of trial speed RMSE fell from 3.092 to 1.672 m/s. There were three final seed batches. The mean paired primary error change was −3.016 (m/s)² (95% seed batch percentile interval [−3.036, −3.003]). [Protocol, commands and results](evidence/carla-1.0-longitudinal-2026-11-18/README.md)

The collector used the official CARLA 1.0 Windows package and its matching client. The recorded map was `Carla/Maps/Town12/Town12`. The profile preserves the C3 steering and reverse drive terms. The test supports its use for the tested forward speed range and programmes. The archived parameters can be loaded explicitly with `VehicleModelParams.from_dict`. The public C3 factory retains its original parameters. [Accepted parameters](evidence/carla-1.0-longitudinal-2026-11-18/accepted-parameters.json)

MyoSuite 3.1.0 and development commit `c93329ec64bc8b544d0b3427bba6766377c3528e` each passed 650 offline tests with six optional or disabled tests skipped. Both environments used myo-sim 0.2.5 and MuJoCo 3.17.0. Ruff, mypy and both distribution builds passed. [Checks and package hashes](evidence/carla-1.0-longitudinal-2026-11-18/checks/full-offline-summary.json)

## Longitudinal fitting objective comparison on 2026-11-18

The derivative fit had lower error than the full trajectory fit on 24 fresh moving probes collected with the official CARLA 1.0 Nissan Patrol in Town12. Each of three seed batches covered all eight conditions. Mean 3 s speed MSE was 0.05864 (m/s)² for the derivative fit and 0.09413 (m/s)² for the full trajectory fit. The paired change was +0.03549 (m/s)² (95% seed batch percentile bootstrap interval [0.03522, 0.03568]). The full trajectory fit failed the prospective acceptance rule. The two fits used the same 24 development drives, five parameters, bounds, prior and trajectory weighting. [Protocol, commands and raw data](evidence/carla-1.0-objective-ablation-2026-11-18/README.md)

MyoSuite 3.1.0 and development revision `c93329ec64bc8b544d0b3427bba6766377c3528e` each passed 664 tests with six skips on the analysis source. Both used MuJoCo 3.17.0 and myo-sim 0.2.5. Ruff, mypy and both distribution builds passed. [Release tests](evidence/carla-1.0-objective-ablation-2026-11-18/checks/full-release-tests.txt) [Development tests](evidence/carla-1.0-objective-ablation-2026-11-18/checks/full-dev-tests.txt) [Package hashes](evidence/carla-1.0-objective-ablation-2026-11-18/checks/full-build-manifest.json)

## CARLA 1.0 and MyoSuite 3.1 on 2026-11-17

The bridge passes offline and live validation against MyoSuite 3.1.0 and current development source. Both retain the public model builder, muscle condition and motor noise APIs used by this package. The model assets were upgraded to `myo-sim` 0.2.5. The official CARLA 1.0 Windows package was installed and tested with its bundled client. The replaced CARLA 0.10 runtime was removed after acceptance.

| Environment | Python | MuJoCo | Passed | Skipped |
| --- | --- | --- | --- | --- |
| MyoSuite 3.1.0 release | 3.12.13 | 3.17.0 | 522 | 11 |
| MyoSuite dev `c93329ec` | 3.12.13 | 3.17.0 | 522 | 11 |
| MyoSuite 3.1.0 minimum physics | 3.10.20 | 3.6.0 | 521 | 12 |
| Primary environment with local embodied human and UI | 3.12.13 | 3.17.0 | 542 | 5 |
| Human driving integration with release | 3.12.13 | 3.17.0 | 120 | 0 |
| Human driving integration with dev | 3.12.13 | 3.17.0 | 120 | 0 |
| Complete primary suite with live CARLA 1.0 enabled | 3.12.13 | 3.17.0 | 546 | 1 |
| MyoSuite dev live CARLA 1.0 tests | 3.12.13 | 3.17.0 | 4 | 0 |

The live server ran on `Town10HD_Opt` with `-nullrhi`. Both RPC versions were `1.0`. Three physical control trials passed. The 416 muscle body completed 1,194 recorded frames and passed all 13 checks for throttle, foot braking, steering, reverse, sequential gears and the parking brake. All vehicles were destroyed and all captured world settings were restored. The final world had no vehicles, asynchronous mode and no fixed timestep.

The real muscle session completed 1,200 consecutive frames at a 0.02 s control period. Maximum clock drift was 0.0000005364 s. Maximum applied control error was 0.00000002952. The competing client test detected the external tick, invalidated its session and applied the emergency brake. Its actor cleanup and settings restoration passed. The development snapshot also passed the control, session and full body tests.

The official ZIP contained 13,916,909,891 bytes and expanded to 15,832,865,292 bytes. All extracted files passed CRC checks. Its SHA256 is `bac25742f49fdc4023170d446493ce76a57502e8b6ae3a377c44887683a3ffcf`. The Python 3.12 wheel SHA256 is `f4308ed738a549c796b4a4ac5f2fe5748c0d347fac1d54dad1dc672d6e4f1e10`. The vendor `VERSION` file names source and content commit `1ad2c15c9280aa10abc985e90ac5b1e6d8ac46d5` and leaves the Unreal Engine commit blank. The reports preserve caller declarations and runtime identity separately.

The new runtime is installed at `C:/Users/localadmin/Desktop/Carla-1.0-Win64-Shipping`. The old `Carla-0.10.0-Win64-Shipping` directory contained 21,892,413,359 bytes and was removed after these checks passed. Its client wheel was replaced in the primary environment. `CARLA_ROOT` points to the new installation. The test server was stopped after the final cleanup probe.

The focused real physics suite passed 88 tests with zero skips. It covered cockpit composition, actual muscle contact, full body control, state refresh, strength scaling, fatigue and seeded motor noise. The isolated full suites skipped optional human, UI, training and OpenSim dependencies, alongside four disabled live tests. The primary environment included the local human and UI projects and training dependencies. It skipped OpenSim and the four live tests. No missing MyoSuite import was accepted as physical validation.

The release source is [`d914c4aa1eea568dd45bcc3d760a83dc9362c093`](https://github.com/MyoHub/myosuite/tree/d914c4aa1eea568dd45bcc3d760a83dc9362c093). The development source is [`c93329ec64bc8b544d0b3427bba6766377c3528e`](https://github.com/MyoHub/myosuite/tree/c93329ec64bc8b544d0b3427bba6766377c3528e). The optional integration checks used human source `e938e90b7d38638fe2c588e5e7f7a6621e41eec2` and UI source `605862bd551401bfce91afb4afcf280b2bef98fd`. The primary environment preserves its existing editable links to `embodied-human-kinematics` and `embodied-ui` on this PC.

A fresh unconstrained release installation reproduced a dependency collision. Distribution metadata listed `mujoco` 3.17.0, while importing `mujoco` returned 4.0.1. `mjviser` 0.0.17 had installed `mujoco-core` 4.0.1 into the same module directory. Removing `mujoco-core`, selecting `mjviser` 0.0.16 and reinstalling MuJoCo restored the 3.17.0 runtime. The new optional extra and shared constraint prevent this resolver outcome. CI additionally checks imported runtime versions and the absence of `mujoco-core`. Current MyoSuite dev already includes the viewer upper bound.

The CARLA runtime guard rejects a matched 0.10 client and server when validation requests release 1.0. It accepts release 1.0 and matching source build suffixes. Exact client and server build equality remains required. Existing explicit 0.10 targets remain available. Source branch names remain caller declarations. All fitted vehicle parameters retain their original CARLA 0.10 calibration identity.

Ruff, formatting, mypy across 24 source files and distribution builds passed. Importing `myosuite_carla` leaves CARLA and MyoSuite unimported. The [retained summary](evidence/carla-1.0-myosuite-3.1-2026-11-17/summary.json) links environment records, test output, JUnit results and the dependency collision evidence.

[Hosted CI](https://github.com/M-Colley/myosuite-carla/actions/runs/44065954237) passed all six offline configurations and both embodied human integration jobs for source revision `334f0b3`. This covers release and development installations on Linux Python 3.10 and 3.14 and Windows Python 3.13. The hosted live job was skipped. The live results above were measured on this Windows PC.

The constrained installation can be reproduced from the bridge root:

```powershell
uv venv --python 3.12 .venv-myosuite31
uv pip install --python .venv-myosuite31/Scripts/python.exe -c constraints/myosuite-3.1.txt 'myosuite==3.1.0' -e '.[myosuite,test,lint,data,analysis,video]'
.venv-myosuite31/Scripts/python.exe -m pytest tests -q --junitxml=artifacts/carla-1-myosuite31/release-tests.xml
uv venv --python 3.12 .venv-myosuite-dev
uv pip install --python .venv-myosuite-dev/Scripts/python.exe -c constraints/myosuite-3.1.txt -e artifacts/dependencies/myosuite-dev -e '.[myosuite,test,lint,data,analysis,video]'
.venv-myosuite-dev/Scripts/python.exe -m pytest tests -q --junitxml=artifacts/carla-1-myosuite31/dev-tests.xml
uv venv --python 3.10 .venv-myosuite31-min
uv pip install --python .venv-myosuite31-min/Scripts/python.exe -c constraints/myosuite-3.1.txt 'myosuite==3.1.0' 'mujoco==3.6.0' -e '.[myosuite,test,lint]'
.venv-myosuite31-min/Scripts/python.exe -m pytest tests -q --junitxml=artifacts/carla-1-myosuite31/minimum-tests.xml
```

Live commands used the installed 1.0 server and matching wheel:

```powershell
$env:CARLA_BRIDGE_LIVE = '1'
$env:CARLA_HOST = '127.0.0.1'
$env:CARLA_PORT = '2000'
$env:CARLA_TIMEOUT = '60'
$env:CARLA_TARGET_REF = '1.0'
$env:CARLA_BUILD_REF = '1.0'
$env:CARLA_BUILD_COMMIT = '1ad2c15c9280aa10abc985e90ac5b1e6d8ac46d5'
$env:CARLA_LIVE_OUTPUT = 'artifacts/carla-1-myosuite31/live-primary-controls.json'
$env:CARLA_FULLBODY_OUTPUT = 'artifacts/carla-1-myosuite31/live-primary-fullbody.json'
$env:CARLA_SESSION_OUTPUT = 'artifacts/carla-1-myosuite31/live-primary-session.json'
.venv/Scripts/python.exe -m pytest tests -q --junitxml=artifacts/carla-1-myosuite31/live-primary-tests.xml
$env:CARLA_LIVE_OUTPUT = 'artifacts/carla-1-myosuite31/live-dev-controls.json'
$env:CARLA_FULLBODY_OUTPUT = 'artifacts/carla-1-myosuite31/live-dev-fullbody.json'
$env:CARLA_SESSION_OUTPUT = 'artifacts/carla-1-myosuite31/live-dev-session.json'
.venv-myosuite-dev/Scripts/python.exe -m pytest tests/test_live_server.py tests/test_live_session.py tests/test_live_fullbody.py -q --junitxml=artifacts/carla-1-myosuite31/live-dev-tests.xml
```

## Speed-dependent steering lag test on 2026-11-04

The surrogate's steer time constant is now `steer_lag + steer_lag_slope |u|`, with `u` the speed before each frame. A zero slope reproduces the constant lag exactly: the archived analysis of seeds 18-21 reran identically. The candidate kept the engine's rate limit (rise 2.5, fall 5.0) and fitted the lag and slope jointly. The gain table, exponent and longitudinal parameters stayed at the default. The code, [design](evidence/steer-lag-speed-2026-11-04/design.md), [fit script](evidence/steer-lag-speed-2026-11-04/fit.py) and [analysis script](evidence/steer-lag-speed-2026-11-04/analyse.py) were committed in `6403eee` at 16:07:49 UTC, before the fit ran. The adoption rule was unchanged from the previous test. The fitted candidate was committed in `fc18954` at 16:08:16 UTC, before the test drives were recorded.

**Fit.** The objective was the lateral fit's: the yaw-rate residual with the measured speed. It covered the steering segments of seeds 0, 3, 10, 12 and 14-21 (271 segments, 96,608 frames above 0.5 m/s), searched on a grid with 1000 segment bootstrap resamples ([fit](evidence/steer-lag-speed-2026-11-04/fit.json)):

- **Lag at standstill:** 0.024 s (95% interval 0.020-0.028).
- **Slope:** 0.0016 s per m/s (0.0010-0.0022). As predicted, the interval excludes zero.
- **Time constant:** 0.026 s at 1 m/s, 0.032 s at 5 m/s and 0.040 s at 10 m/s, close to the earlier constant 0.039 s.
- **Training error:** 0.376 deg/s, against 0.391 for the best constant lag. With `evaluate_vehicle_model`, the candidate scored 0.235 deg/s against 1.199 for the default, 0.325 for the engine rates with the default lag and 0.263 for the previous constant-lag candidate.

The fit's fast path matched `evaluate_vehicle_model` to 2e-16 deg/s.

**Test.** The CARLA 0.10.0 server ran with `-nullrhi` after 13.6 GB of commit memory was confirmed free; it held 3.9 GB, and at least 11 GB stayed free. Server and client reported `0.10.0` on `Town10HD_Opt`. Fresh seeds 22-25 were recorded from 16:09:25 to 16:10:17 UTC. Of 136 segments, 116 were kept: 31 low-speed sweeps, 28 holds, 26 doublets, 15 sweeps at 2-10 m/s and 16 at 8-14 m/s. The 20 discarded segments had 14 collisions and 6 roll strikes. The [data](evidence/steer-lag-speed-2026-11-04/data.zip) include every collection log.

The candidate met every check, so `carla_nissan_patrol()` now holds it ([analysis](evidence/steer-lag-speed-2026-11-04/analysis.json)):

| Check (measured speed unless noted) | Default | Candidate | Result |
| --- | --- | --- | --- |
| Control: fresh 2-10 m/s sweeps, open loop, ≤ 0.674 deg/s | 0.340 deg/s | — | pass |
| (a) Low-speed sweeps, holds and doublets pooled, ≥ 25% lower | 1.490 deg/s | 0.254 deg/s (−83%) | pass |
| (b) Low-speed sweeps | 0.559 | 0.266 (−52%) | pass |
| (b) Holds | 1.237 | 0.140 (−89%) | pass |
| (b) Doublets | 2.714 | 0.365 (−87%) | pass |
| (c) 2-10 m/s sweeps, ≤ +5% | 0.157 | 0.110 (−30%) | pass |
| (c) 8-14 m/s sweeps, ≤ +5% | 0.116 | 0.105 (−9%) | pass |
| (d) Pooled (a) segments, open loop, not higher | 2.673 | 1.757 (−34%) | pass |
| (e) Original held-out seeds 1, 2, 4, open loop, ≤ +5% | 0.128 deg/s; 3 s errors | 0.120 deg/s (−6%); 3 s errors unchanged | pass |
| (f) Muscle-driven drives, open loop, ≤ +5% | 0.144 deg/s, 0.646 m | 0.111 deg/s, 0.646 m | pass |

On the original held-out seeds, the 2-10 m/s sweeps went from 0.337 to 0.314 deg/s and the 8-14 m/s sweeps from 0.091 to 0.082. The 3 s position errors did not change, because these segments start steering after 3 s. The held-out open-loop speed error stays at 0.53 m/s, since longitudinal parameters are unchanged.

Secondary results:

- **Earlier candidates on seeds 22-25.** The engine-rate model with the default lag scored 0.453, 0.244 and 0.434 deg/s on low-speed sweeps, holds and doublets; its 2-10 and 8-14 m/s sweeps were unchanged. The previous constant-lag candidate scored 0.299, 0.161 and 0.381, but its 8-14 m/s sweeps rose again, to 0.144 (+24%).
- **Seeds 11 and 13** (held out from every fit, inspected before). The candidate reduced the error from 0.869 to 0.252 deg/s.
- **Full-body phases.** `steer_right` went from 2.53 to 0.51 deg/s, with its final heading error from 1.45° to 0.23°; `steer_left` went from 0.19 to 0.08 deg/s.

This is the third test of the rate limit and the first candidate to pass. Its training data included seeds 14-21 from the two earlier tests, so seeds 22-25 are its only fresh evidence. The constant-lag variant failed on 8-14 m/s sweeps in two independent test sets, while the speed-dependent lag improved them. Results that built the default surrogate at run time, such as the 2026-10-28 closed-loop calibration, actuation comparison and trial videos, used earlier steering dynamics. They reproduce at their recorded bridge revisions.

```powershell
.venv/Scripts/python.exe evidence/steer-lag-speed-2026-11-04/fit.py --sysid artifacts/vehicle-sysid --wide artifacts/vehicle-sysid-wide --first artifacts/steer-rate-limit --second artifacts/steer-rate-lag --previous evidence/steer-rate-lag-2026-11-04/fit.json --output evidence/steer-lag-speed-2026-11-04/fit.json
.venv/Scripts/python.exe examples/identify_vehicle.py --host 127.0.0.1 --seeds 22 23 24 25 --launch 0 --hand-brake 0 --reverse 0 --steer 4 --steer-fast 4 --steer-low 8 --steer-hold 8 --steer-doublet 10 --data artifacts/steer-lag-speed
.venv/Scripts/python.exe evidence/steer-lag-speed-2026-11-04/analyse.py --candidate evidence/steer-lag-speed-2026-11-04/fit.json --previous evidence/steer-rate-lag-2026-11-04/fit.json --fresh artifacts/steer-lag-speed --wide artifacts/vehicle-sysid-wide --sysid artifacts/vehicle-sysid --muscle artifacts/scenario-lead_vehicle_braking-carla artifacts/scenario-takeover_request-carla artifacts/scenario-lane_change-carla artifacts/ue55-fullbody-loads --output evidence/steer-lag-speed-2026-11-04/analysis.json
```

With the new default and `Desktop/embodied-human/src` on `PYTHONPATH`, the bridge suite passed 520 tests with the four live tests skipped. Two new tests check the speed-dependent lag frame by frame and a fit with a fixed slope. The embodied human suite passed 561 tests with 24 optional tests skipped. Ruff, formatting and mypy passed.

## Joint steering rise rate and lag test on 2026-11-04

This run fitted the steering rise rate and lag together and tested them on fresh drives. The [design](evidence/steer-rate-lag-2026-11-04/design.md) and the [fit](evidence/steer-rate-lag-2026-11-04/fit.py) and [analysis](evidence/steer-rate-lag-2026-11-04/analyse.py) scripts were committed in `0c0acf0` at 15:06:15 UTC, before the fit ran. The fitted candidate was committed in `2d19c54` at 15:06:42 UTC, before the test drives were recorded. The gain table, exponent and longitudinal parameters stayed at the default, and the fall rate at 5.0.

**Fit.** The objective was the lateral fit's: the yaw-rate residual with the measured speed. It covered the steering segments of seeds 0, 3, 10, 12 and 14-17 (152 segments, 54,068 frames above 0.5 m/s), searched on a grid. Resampling segments 1000 times gave 95% intervals:

- **Rise rate:** 2.5 per second (2.45-2.6), the engine value.
- **Lag:** 0.030 s (0.028-0.034), against 0.039 s in the default.
- **Training error:** 0.397 deg/s, against 1.960 for the default and 0.450 for the engine rates with the default lag.

The secondary split held its prediction. Segments below 3 m/s gave a lag of 0.026 s (0.022-0.034) and a rise rate of 2.45. Segments at or above 3 m/s gave 0.038 s (0.034-0.042) and 2.85 ([fit](evidence/steer-rate-lag-2026-11-04/fit.json)). The fit's fast path matched `evaluate_vehicle_model` to 8e-16 deg/s.

**Test.** The CARLA 0.10.0 server ran with `-nullrhi`, as before. A first start at 15:07 UTC was stopped after 30 s, because the user's training jobs left under 2 GB of commit memory free. A second start at 15:13 UTC had about 18 GB free with the server loaded. Server and client reported `0.10.0` on `Town10HD_Opt`. Fresh seeds 18-21 were recorded from 15:14:55 to 15:17:10 UTC. Of 136 segments, 119 were kept: 30 low-speed sweeps, 29 holds, 32 doublets, 12 sweeps at 2-10 m/s and 16 at 8-14 m/s. The 17 discarded segments had 13 collisions and 4 roll strikes. The [data](evidence/steer-rate-lag-2026-11-04/data.zip) include every collection log.

The candidate failed check (c), so the default is unchanged ([analysis](evidence/steer-rate-lag-2026-11-04/analysis.json)). The design had named (b) or (c) as where a speed-dependent delay would show.

| Check (measured speed unless noted) | Default | Candidate | Result |
| --- | --- | --- | --- |
| Control: fresh 2-10 m/s sweeps, open loop, ≤ 0.674 deg/s | 0.329 deg/s | — | pass |
| (a) Low-speed sweeps, holds and doublets pooled, ≥ 25% lower | 1.857 deg/s | 0.313 deg/s (−83%) | pass |
| (b) Low-speed sweeps | 0.541 | 0.244 | pass |
| (b) Holds | 1.690 | 0.235 | pass |
| (b) Doublets | 3.091 | 0.438 | pass |
| (c) 2-10 m/s sweeps, ≤ +5% | 0.146 | 0.106 | pass |
| (c) 8-14 m/s sweeps, ≤ +5% | 0.095 | 0.133 (+39%) | fail |
| (d) Pooled (a) segments, open loop, not higher | 2.832 | 1.570 | pass |
| (e) Original held-out seeds 1, 2, 4, open loop, ≤ +5% | 0.128 deg/s; 3 s errors | 0.133 deg/s (+4%); 3 s errors unchanged | pass |
| (f) Muscle-driven drives, open loop, ≤ +5% | 0.144 deg/s, 0.646 m | 0.109 deg/s, 0.646 m | pass |

Secondary results:

- **Engine rates on the new seeds.** The engine-rate model of the previous test (rise 2.5, fall 5.0, default lag) improved the low-speed sweeps this time, from 0.541 to 0.400 deg/s. Holds fell to 0.292 and doublets to 0.457. The 2-10 and 8-14 m/s sweeps were unchanged, since their commands never reach the limit. It was not the candidate here, so this does not adopt it.
- **Seeds 11 and 13** (held out from every fit, inspected before). The candidate reduced the error from 0.869 to 0.281 deg/s, and the engine rates to 0.379.
- **Full-body phases.** The candidate brought `steer_right` from 2.53 to 0.55 deg/s and `steer_left` from 0.19 to 0.11.

**Post-hoc pooling.** This was added after the rule failed and belongs to neither design ([script](evidence/steer-rate-lag-2026-11-04/posthoc.py), [results](evidence/steer-rate-lag-2026-11-04/posthoc.json)). Over seeds 14-21, the engine-rate model lowered the measured-speed error in every kind its limit reaches: low-speed sweeps from 0.484 to 0.431 deg/s, holds from 1.726 to 0.304 and doublets from 2.517 to 0.393. The other kinds were unchanged. Its failure on seeds 14-17 therefore looks like sampling variation in the sweeps, but that needs its own test. Both runs agree that the steering delay grows with speed. A shorter constant lag helps at 1-3 m/s and hurts at 8-14 m/s, which a speed-dependent lag would have to resolve. Two follow-ups would each need fresh seeds and a fixed rule: the engine-rate model under the rule of `abf6f08`, or the rate limit with a speed-dependent lag.

```powershell
.venv/Scripts/python.exe evidence/steer-rate-lag-2026-11-04/fit.py --sysid artifacts/vehicle-sysid --wide artifacts/vehicle-sysid-wide --fresh artifacts/steer-rate-limit --output evidence/steer-rate-lag-2026-11-04/fit.json
.venv/Scripts/python.exe examples/identify_vehicle.py --host 127.0.0.1 --seeds 18 19 20 21 --launch 0 --hand-brake 0 --reverse 0 --steer 4 --steer-fast 4 --steer-low 8 --steer-hold 8 --steer-doublet 10 --data artifacts/steer-rate-lag
.venv/Scripts/python.exe evidence/steer-rate-lag-2026-11-04/analyse.py --candidate evidence/steer-rate-lag-2026-11-04/fit.json --fresh artifacts/steer-rate-lag --wide artifacts/vehicle-sysid-wide --sysid artifacts/vehicle-sysid --muscle artifacts/scenario-lead_vehicle_braking-carla artifacts/scenario-takeover_request-carla artifacts/scenario-lane_change-carla artifacts/ue55-fullbody-loads --output evidence/steer-rate-lag-2026-11-04/analysis.json
.venv/Scripts/python.exe evidence/steer-rate-lag-2026-11-04/posthoc.py --candidate evidence/steer-rate-lag-2026-11-04/fit.json --first artifacts/steer-rate-limit --second artifacts/steer-rate-lag --output evidence/steer-rate-lag-2026-11-04/posthoc.json
```

No library code changed in this run. With `Desktop/embodied-human/src` on `PYTHONPATH`, the bridge suite passed 518 tests with the four live tests skipped. Ruff, formatting and mypy passed.

## Steering input rate limit test on 2026-11-04

The surrogate can now apply Chaos's steering input rate limit (`steer_rise_rate`, `steer_fall_rate`) to the command before its steering lag. Zero, the default, leaves the command unlimited. This run tested whether `carla_nissan_patrol()` should take the engine's rates (2.5 rising, 5.0 falling per second), with nothing refitted. The code, the [design](evidence/steer-rate-limit-2026-11-04/design.md) and its [analysis script](evidence/steer-rate-limit-2026-11-04/analyse.py) were committed in `abf6f08` at 14:46:47 UTC, before recording. The CARLA 0.10.0 server used for the wider identification ran again with `-nullrhi`, while two unrelated jobs kept the GPU fully busy. Server and client reported `0.10.0` on `Town10HD_Opt`. Fresh seeds 14-17 were recorded from 14:47:55 to 14:48:45 UTC. Each seed had 8 low-speed sweeps, 8 step-and-hold segments, 10 step doublets at 3-10 m/s and 3 control sweeps. Of 116 segments, 97 were kept. Of the 19 discarded (10 collisions, 9 roll strikes), 14 were doublets, 11 of them steering left first. The kept doublets therefore lean towards right-first steps and smaller lateral loads. The [data](evidence/steer-rate-limit-2026-11-04/data.zip) include every collection log.

The candidate failed the rule on one check, so the default is unchanged ([analysis](evidence/steer-rate-limit-2026-11-04/analysis.json)). Measured-speed errors use the logged speed in place of the modelled one, which isolates the steering model.

| Check | Default | Rate limit | Result |
| --- | --- | --- | --- |
| Control: fresh 2-10 m/s sweeps, open loop, ≤ 0.674 deg/s | 0.419 deg/s | 0.419 deg/s | pass |
| (a) Measured-speed yaw-rate RMSE, 86 fresh segments, ≥ 25% lower | 1.364 deg/s | 0.363 deg/s (−73%) | pass |
| (b) Lower in each kind: doublets (26) | 1.858 deg/s | 0.319 deg/s | pass |
| (b) Lower in each kind: holds (29) | 1.761 deg/s | 0.315 deg/s | pass |
| (b) Lower in each kind: low-speed sweeps (31) | 0.427 deg/s | 0.461 deg/s (+8%) | fail |
| (c) Open-loop yaw-rate RMSE, fresh segments, not higher | 2.532 deg/s | 1.790 deg/s | pass |
| (d) Original held-out seeds 1, 2, 4, ≤ +1% | 0.128 deg/s, 3 s errors | identical | pass |
| (e) Muscle-driven drives, ≤ +5% | 0.144 deg/s, 0.646 m | 0.117 deg/s, 0.646 m | pass |

The pre-stated secondary predictions held:

- **Rates.** The measured-speed error was lowest at a rise rate of 2.75 (predicted 2.0-3.0; 0.302 against 0.363 deg/s at 2.5) and a fall rate of 5.0 (predicted 4.0-6.0). Without a fall limit it was 0.956 deg/s.
- **Full-body steering.** The limit cut the `steer_right` phase's yaw-rate RMSE from 2.53 to 0.71 deg/s and its final heading error from 1.45° to 0.12°; `steer_left` went from 0.19 to 0.16 deg/s. These phases were inspected before, so this is weaker evidence than the fresh seeds. The onset that the exponent entry below attributed to missing tyre relaxation is instead the input rate limit.
- **Refit.** Training seeds 0 and 3 never reach the limit, and a refit with `--steer-rate-limit 2.5 5` reproduced the default's parameters exactly.
- **By steer band** (measured speed): the error fell from 1.149 to 0.247 deg/s at |S| ≤ 0.51, from 0.982 to 0.349 at 0.51-0.75 and from 2.227 to 0.638 above 0.75.

**Post-hoc look at the sweeps.** This was added after the rule failed and is not part of the design ([script](evidence/steer-rate-limit-2026-11-04/diagnose.py), [results](evidence/steer-rate-limit-2026-11-04/diagnosis.json)). Only 12 of the 31 sweeps reach the limit; their peak command rates are 2.5-3.7 per second. Of these, 11 got worse and one better. With a rise rate of 2.75 the sweeps improve too (0.411 deg/s), and every kind's best rise rate lies at 2.75-3.0. With the limit but without the 0.039 s steering lag, which was fitted without the limit, the sweeps fall to 0.232 deg/s and holds stay at 0.333. Doublets, however, rise to 0.747 deg/s and the original held-out seeds from 0.095 to 0.170. The lag is needed at speed but too long at 1-3 m/s. That pattern fits a yaw response that slows with speed, as in a dynamic single-track model, which the kinematic surrogate's constant lag cannot represent. Two follow-ups would each need fresh seeds and their own rule: identifying the rise rate and lag jointly, and a speed-dependent steering delay.

After the analysis, the limit was changed to return the command itself when inactive; before, it added round-off of order 1e-17. The refit check had differed by up to 2e-10 rad before this change and matched exactly after it. The rerun analysis and diagnosis matched the first run's outputs exactly.

```powershell
.venv/Scripts/python.exe examples/identify_vehicle.py --host 127.0.0.1 --seeds 14 15 16 17 --launch 0 --hand-brake 0 --reverse 0 --steer 3 --steer-low 8 --steer-hold 8 --steer-doublet 10 --data artifacts/steer-rate-limit
.venv/Scripts/python.exe evidence/steer-rate-limit-2026-11-04/analyse.py --fresh artifacts/steer-rate-limit --sysid artifacts/vehicle-sysid --muscle artifacts/scenario-lead_vehicle_braking-carla artifacts/scenario-takeover_request-carla artifacts/scenario-lane_change-carla artifacts/ue55-fullbody-loads --output evidence/steer-rate-limit-2026-11-04/analysis.json
.venv/Scripts/python.exe evidence/steer-rate-limit-2026-11-04/diagnose.py --fresh artifacts/steer-rate-limit --sysid artifacts/vehicle-sysid --output evidence/steer-rate-limit-2026-11-04/diagnosis.json
.venv/Scripts/python.exe examples/fit_vehicle_model.py --train artifacts/vehicle-sysid/seed0 artifacts/vehicle-sysid/seed3 --steer-rate-limit 2.5 5 --output artifacts/steer-rate-limit/refit-check.json
```

With `Desktop/embodied-human/src` on `PYTHONPATH`, the bridge suite passed 518 tests with the four live tests skipped. Three new tests check Chaos's interpolation frame by frame, exact rollouts of rate-limited drives, and a fit with a fixed limit. The embodied human suite passed 561 tests with 24 optional tests skipped. Ruff, formatting and mypy passed.

## Wider steering identification on 2026-11-04

The [design](evidence/vehicle-sysid-wide-2026-11-04/design.md) was committed in `20e02ed` at 12:15:21 UTC before recording. It fixed the segments, the split, the analyses and the adoption rule. The CARLA 0.10.0 / UE5.5 package in `C:/Users/localadmin/Desktop/Carla-0.10.0-Win64-Shipping` (CARLA `ada75f920642e18cace0a9f85ecf9d4077ddb531`) ran with `-nullrhi`, so it held no GPU context while two unrelated GPU jobs kept the card busy. Server and client reported `0.10.0` on `Town10HD_Opt`. Seeds 10-13 were recorded from 12:16:19 to 12:16:49 UTC. Each seed had 10 low-speed sweeps (0.8-3 m/s, amplitude 0.4-1.0), 8 step-and-hold segments (±0.2-1.0) and 3 original 2-10 m/s sweeps as a control. Of 84 segments, 71 were kept. Nine collisions and four roll strikes were discarded, including 9 of 32 holds; 6 of these 9 holds had |S| of at least 0.68, so near full lock is under-sampled. The [data](evidence/vehicle-sysid-wide-2026-11-04/data.zip) include every collection log.

**Control.** On the five held-out control sweeps the current default's yaw-rate RMSE was 0.075 deg/s, against a limit of 0.674. The session therefore reproduces the original one.

**Steady state.** The settled road-wheel angles of 23 holds fit `g sgn(S) |S|^p` with p = 1.92 ± 0.05 and g = 0.94 rad. The current default (p = 1.974, identified only to |S| = 0.51) predicts them with an RMSE of 0.08° at |S| ≤ 0.51 (10 holds) and 0.09° at 0.51-0.75 (9 holds). At 0.75-1.0 the RMSE is 2.88° (4 holds, mean −0.73°). The retained linear fit misses by 1.98°, 7.96° and 19.9°.

**Extrapolation and refit.** In open loop, the default's yaw-rate RMSE on the 33 held-out low-speed segments was 2.46 deg/s (linear fit 2.98). By band: 0.37 for narrow |S| at identified speed, 0.94 narrow and slow, 2.19 wide at identified speed, and 3.39 wide and slow (20 segments). The refit on seeds 0, 3, 10 and 12 identified p = 1.817 and a lag of 0.063 s. Its gains fell from 0.986 rad at 0-1 m/s to 0.70 rad above 15 m/s. It did not meet the rule, and the default is unchanged ([analysis](evidence/vehicle-sysid-wide-2026-11-04/analysis.json), [rejected fit](evidence/vehicle-sysid-wide-2026-11-04/rejected-refit.json)):

| Check | Default | Refit | Result |
| --- | --- | --- | --- |
| (a) Held-out low-speed yaw-rate RMSE (seeds 11, 13) | 2.458 deg/s | 1.241 deg/s | pass |
| (b) Original held-out yaw-rate RMSE (seeds 1, 2, 4), ≤ +5% | 0.128 deg/s | 0.238 deg/s (+86%) | fail |
| (c) 3 s position error, original `steer` | 0.279 m | 0.333 m (+19%) | fail |
| (c) 3 s position error, original `steer_fast` | 0.623 m | 0.895 m (+44%) | fail |
| (c) 3 s position error, muscle-driven drives | 0.646 m | 0.792 m (+23%) | fail |

The refit's other position groups improved: launches went from 0.524 to 0.290 m and hand-brake stops from 0.461 to 0.172 m. Reverse was unchanged within the tolerance (0.0561 to 0.0567 m).

**Post-hoc diagnosis.** This analysis was added after the rule failed and is not part of the design ([script](evidence/vehicle-sysid-wide-2026-11-04/diagnose.py), [results](evidence/vehicle-sysid-wide-2026-11-04/diagnosis.json)). All errors below use the measured speed, as in the lateral fit.

- **Speed error dominates.** With the measured speed, the default's yaw-rate RMSE on the new held-out segments falls from 2.46 to 1.10 deg/s, and the refit's to 1.08. So the refit's open-loop gain came from its longitudinal part. On the 30 original held-out steering segments its steering is worse (0.507 against 0.173 deg/s).
- **Tyre relaxation does not explain the rest.** A road-wheel-angle lag with time constant `sigma / v`, fitted on seeds 10 and 12 (sigma = 0.091 m), raised the error on every set: training 1.04 to 1.26, new 1.10 to 1.28, original 0.173 to 0.232 deg/s.
- **Chaos's steering input rate limit does.** The UE5.8 engine source (`ChaosVehicleMovementComponent`) limits the raw steering input before the curve: the magnitude rises at 2.5 per second and falls at 5.0 per second. CARLA's C++ in the 1.0 tag and `ue58-dev` overrides only the curve. The vehicle blueprints were not inspected. Applied to the commands with no fitted parameter, the limit cut the default's error from 1.04 to 0.44 deg/s on training seeds and from 1.10 to 0.48 on the held-out seeds. The original segments stayed at 0.173, because their sweeps never reach the limit. Dropping the 0.039 s lag as well gave 0.37 and 0.34 deg/s; the lag remains needed. The UE5.5 defaults were not read, but the parameter-free agreement indicates the same rates in 0.10.0.

The rate limit is a candidate structural addition to the surrogate. It needs its own confirmatory test on fresh seeds before it changes the default. The refit's longitudinal improvement at low speed also needs one.

```powershell
.venv/Scripts/python.exe examples/identify_vehicle.py --host 127.0.0.1 --seeds 10 11 12 13 --launch 0 --hand-brake 0 --reverse 0 --steer 3 --steer-low 10 --steer-hold 8 --data artifacts/vehicle-sysid-wide
.venv/Scripts/python.exe examples/fit_vehicle_model.py --train artifacts/vehicle-sysid/seed0 artifacts/vehicle-sysid/seed3 artifacts/vehicle-sysid-wide/seed10 artifacts/vehicle-sysid-wide/seed12 --test artifacts/vehicle-sysid/seed1 artifacts/vehicle-sysid/seed2 artifacts/vehicle-sysid/seed4 artifacts/vehicle-sysid-wide/seed11 artifacts/vehicle-sysid-wide/seed13 --test-by-phase artifacts/scenario-lead_vehicle_braking-carla artifacts/scenario-takeover_request-carla artifacts/scenario-lane_change-carla artifacts/ue55-fullbody-loads --output artifacts/vehicle-sysid-wide/refit.json
.venv/Scripts/python.exe evidence/vehicle-sysid-wide-2026-11-04/analyse.py --wide artifacts/vehicle-sysid-wide --sysid artifacts/vehicle-sysid --linear evidence/ue55-vehicle-surrogate.json --refit evidence/vehicle-sysid-wide-2026-11-04/rejected-refit.json --muscle artifacts/scenario-lead_vehicle_braking-carla artifacts/scenario-takeover_request-carla artifacts/scenario-lane_change-carla artifacts/ue55-fullbody-loads --output evidence/vehicle-sysid-wide-2026-11-04/analysis.json
.venv/Scripts/python.exe evidence/vehicle-sysid-wide-2026-11-04/diagnose.py --wide artifacts/vehicle-sysid-wide --sysid artifacts/vehicle-sysid --refit evidence/vehicle-sysid-wide-2026-11-04/rejected-refit.json --output evidence/vehicle-sysid-wide-2026-11-04/diagnosis.json
```

The archived analysis and diagnosis were regenerated after formatting the scripts and matched byte for byte. The recorder's new segment kinds default to zero, so earlier seeds draw the same values. With `Desktop/embodied-human/src` on `PYTHONPATH`, the bridge suite passed 515 tests with the four live tests skipped. The venv's editable `embodied_human` points to another checkout without `driving_evaluation`, which skips one more test. Ruff, formatting and mypy passed.

## Steering exponent in the vehicle surrogate on 2026-11-04

The surrogate's road-wheel angle is now `G(|u|) sgn(S) |S|^p`, with the exponent `p` identified jointly with the gain table and lag. The refit used the retained command, training seeds 0 and 3 (319 s) and held-out seeds 1, 2 and 4 (526 s) plus the muscle-driven CARLA drives. With `--steer-exponent 1` it reproduced the retained linear fit exactly (largest gain difference 0.0, identical held-out errors). Longitudinal parameters are unaffected.

The adoption rule was set before fitting: the exponent fit replaces the default only if held-out yaw-rate RMSE decreases in both steering groups and neither the overall held-out yaw-rate RMSE nor any 3 s position error increases. The structural choice is not blind: the shape analysis of the CARLA 1.0 review below inspected all five seeds, and CARLA's source independently gives the squared curve. The exponent and gains were fitted on seeds 0 and 3 only.

The identified exponent is 1.974. The gain table falls smoothly from 0.978 rad at standstill to 0.856 rad above 15 m/s, where the linear fit had needed 0.489 to 0.102 rad; most of its apparent speed dependence was the amplitude dependence of the squared curve. Steering lag is 0.039 s (linear fit 0.038 s). The training lateral residual fell from 0.93 to 0.15 deg/s.

| Held-out set | Yaw-rate RMSE, linear | Yaw-rate RMSE, exponent | 3 s position error, linear → exponent |
| --- | --- | --- | --- |
| All 60 segments | 0.761 deg/s | 0.128 deg/s | 0.452 → 0.452 m |
| Steering 2-10 m/s | 2.231 deg/s | 0.337 deg/s | 0.279 → 0.279 m |
| Steering 8-14 m/s | 0.691 deg/s | 0.091 deg/s | 0.623 → 0.623 m |
| Muscle-driven drives (29 segments) | 0.562 deg/s | 0.144 deg/s | 0.651 → 0.646 m |

The rule was met and `carla_nissan_patrol()` now holds the exponent fit ([report](evidence/ue55-vehicle-surrogate-exponent.json)); the [linear report](evidence/ue55-vehicle-surrogate.json) is retained. Among the muscle-driven drives, the lane change's final heading error fell from 5.33° to 0.82° and the takeover's from 1.18° to 0.01°. One phase is worse: the full-body `steer_right` yaw-rate RMSE rose from 1.95 to 2.53 deg/s (final heading error 1.13° to 1.45°), while `steer_left` fell from 0.97 to 0.19 deg/s. Steering is identified from 2.4 to 13.6 m/s and up to steer 0.51; full lock extrapolates the power law. Parameters saved without `steer_exponent` load as linear. Results that built the default surrogate at run time, such as the 2026-10-28 closed-loop calibration, actuation comparison and trial videos, used the linear fit; they reproduce at their recorded bridge revisions, and rerunning them at this revision drives a different steering map. In both full-body steering phases the settled road-wheel angle matches the measurement within 0.1° (right 9.00° modelled, 8.90° measured; left −7.67°, −7.58°), so the `steer_right` increase comes from its one-second onset, which a kinematic model without tyre relaxation does not represent. These phases run at 1.1-2.2 m/s, below the identified range, where the lowest identified gain is held. With the new default, the bridge suite passed 515 tests with the four live tests skipped, and the embodied human suite passed 561 tests with 24 optional tests skipped; ruff and mypy passed. A new test recovers an exponent of 2 from squared synthetic drives.

```powershell
.venv/Scripts/python.exe examples/fit_vehicle_model.py --train artifacts/vehicle-sysid/seed0 artifacts/vehicle-sysid/seed3 --test artifacts/vehicle-sysid/seed1 artifacts/vehicle-sysid/seed2 artifacts/vehicle-sysid/seed4 --test-by-phase artifacts/scenario-lead_vehicle_braking-carla artifacts/scenario-takeover_request-carla artifacts/scenario-lane_change-carla artifacts/ue55-fullbody-loads --output artifacts/surrogate-refit-2026-11-04/exponent.json
.venv/Scripts/python.exe examples/fit_vehicle_model.py <same arguments> --steer-exponent 1 --output artifacts/surrogate-refit-2026-11-04/linear.json
```

## CARLA 1.0 source review on 2026-11-04

This is a source and data review, not a live run: no CARLA 1.0 server or wheel was executed. Upstream `carla-simulator/carla` was fetched read-only into the pinned worktree's repository. The `1.0` tag and branch `ue5/1.0` point to `ecb0af47fcd991c0ec6f48433df2a09721b2fec8` (2026-11-02), 40 commits after the reviewed `defabe35`; `ue58-dev` was at `a3c6d7f4f017cdce9f344219d17c3cdf4bb69374` (2026-11-04). CMake sets `CARLA_VERSION` to `1.0`. The GitHub releases list ended at 0.9.16. CARLA's download server returned a Linux `CARLA_1.0.tar.gz` of 13,985,818,522 bytes, last modified 2026-11-02 09:36:05 UTC, and 404 for the analogous Windows path.

`LibCarla/source/carla/client` and `rpc` are unchanged from `defabe35`. The Python bindings changed only in `Control.cpp` (gear-ratio lists), OSM2ODR export and documentation, so the calls of the bridge and of `embodied-ui`'s `CarlaEngine` are unaffected. Behavioural changes found in the tag: forced linear steering input (`674a3a70e`, already in `defabe35`), the geolocation north axis (`2466fff9c`), runtime wheel physics control and friction triggers (`538ecebea`), and the version (`8d30115a8`). Of the nine client fixes in validation snapshot `ee5859b4`, the tag has an independent gear-ratio fix; PR 9999 was open and approved, the other seven closed unmerged.

The retained 0.10.0 Nissan Patrol drives used Chaos's squared steering input curve. With the effective road-wheel angle `atan(L * yaw_rate / v)` fitted as `g * sign(s) * |s|**p`, the best exponent was 2.00 (2-4 m/s, 661 samples) and 1.95 in the 4-6, 6-8, 8-10 and 10-14 m/s bands (621, 902, 826 and 146 samples). A linear fit left 33, 139, 313, 49 and 17 times the squared error. The squared gain was 0.90 to 0.97 rad, and the per-sweep linear gain grew in proportion to the sweep amplitude (4-6 m/s: 0.083 rad at amplitude 0.10, 0.441 rad at 0.54). Within 19 single sweeps the median exponent was 1.95 (quartiles 1.95 and 1.95). The [analysis](evidence/carla-1.0-review/steer-input-curve.json) ran on seeds 0-4 of [the sysid archive](evidence/ue55-vehicle-sysid.zip) with the yaw rate one frame after the command:

```powershell
python -I evidence/carla-1.0-review/steer_input_curve.py evidence/ue55-vehicle-sysid.zip evidence/carla-1.0-review/steer-input-curve.json
```

`DriveRecorder` now stores the CARLA server version with each recording. The recording test double now increases latitude towards −y, matching 0.10.0 and 1.0. [COMPATIBILITY.md](COMPATIBILITY.md#carla-10) lists the consequences: the 0.10.0 surrogate, steering gains and wheel calibration need re-identification on 1.0, and live validation there remains pending. The bridge suite passed 513 tests with the four live tests skipped (127 s); ruff and mypy passed.

## Actuator correction and independent evaluation on 2026-10-28

The corrected actuator interface reduced mean test normalized trajectory MSE from 0.7686406859 to 0.6987135337 (9.10%). The paired change was −0.0699271523 (95% source bootstrap interval [−0.1654942475, 0.02120664355]). The interval includes zero. The result is `inconclusive_contextual_candidate`. Global defaults remain unchanged.

| Mean source test metric | Legacy actuator interface | Corrected actuator interface |
| --- | --- | --- |
| Speed RMSE | 0.88229290 m/s | 0.83071484 m/s |
| Bumper gap RMSE | 3.41394387 m | 3.59434404 m |
| Acceleration RMSE | 0.85608742 m/s² | 0.75578731 m/s² |

The experiment compared three fixed configurations on 32 development tracks sampled from the 112 previously inspected tracks. Arm A used legacy actuation and the baseline IDM. Arm B used the vehicle inverse and measured pedal feedback with the same IDM parameters. Arm C combined corrected actuation with the earlier component IDM fit. Development objective values were 1.03503493, 1.00556169, and 1.10160000, respectively. Development selection therefore chose B. The selected configuration was stored before test jobs began.

The independent test used 24 fresh tracks outside all 112 inspected identities. Each track had one complete 20 second window and two common simulation seeds (117 and 118). The test contained 48 matched seed pairs and 96 physical episodes. Development contributed 96 episodes. All 192 episodes completed without collision, road departure, numerical failure, or incomplete coverage. Each worker reused one 114 muscle MyoSuite body. All worker protocols and surrogate vehicles were closed after execution.

The primary score first averages metric RMSE across seeds within each source. It then squares normalized errors across speed, bumper gap, and acceleration. The fixed normalization scales remain 1 m/s, 5 m, and 1 m/s². Sources receive equal weights. The paired source bootstrap uses 5,000 resamples. Complete safe pairs and an upper 95% error change below zero are required for contextual acceptance. An independent audit reproduced all development distances, the selected arm, every episode RMSE, and the test interval.

The engineering reference grid contained nine conditions per interface (18 trials). Initial speeds were 5, 10, and 15 m/s. Acceleration demands were −1, 0, and +1 m/s². Both interfaces were scored at common times after two seconds. Feasible reference acceleration becomes zero after the reference vehicle stops. Mean reference grid tracking RMSE decreased from 0.54323634 to 0.08542668 m/s². This metric was computed from the 18 saved traces after physical execution. The traces remained unchanged. This consistency check uses the same fitted vehicle model for inverse control and simulation.

The comparison design was fixed before its simulation calls. Development selection was written at 16:17:36 UTC. Test workers started at approximately 16:17:37 UTC. Human source revision `e938e90b7d38638fe2c588e5e7f7a6621e41eec2` and bridge source revision `d545099dd1766c0f044cab74810620ff39e0381c` were committed at 16:17:46 UTC. The first completed test result was written at 16:17:47 UTC. The source commits occurred during the transition to testing. Runtime model source hashes remained unchanged throughout execution.

The [fixed design](evidence/actuation-improvement-2026-10-28/design.json) and [study evidence archive](evidence/actuation-improvement-2026-10-28/study-evidence.zip) retain source assignments, configurations, all episodes, selection records, commands, and provenance. The local montage is `artifacts/actuation-improvement-videos/held-out-trials.mp4`. Its two illustrative sources, `ngsim:1136:2` and `ngsim:1193:2`, were chosen by ascending test source identifier. These videos show verified offline replays.

The completed full suites passed 513 bridge tests with four live tests skipped and 561 human tests with 24 optional tests skipped. Ten targeted tracking and video checks also passed. Ruff and mypy passed for both packages. Formatting checks passed for the changed Python files. Wheel and source builds passed. The environment used Python 3.12.13, MuJoCo 3.17.0, NumPy 2.5.4, and SciPy 1.17.1. MyoSuite used development revision `37c8b863fe448f8fff2b29eb62a53a269b79d16f`.

The longitudinal controller receives exact vehicle telemetry in this experiment. The human estimator covers lateral state. Recorded vehicles differ from the fitted Nissan Patrol surrogate. Perception error, vehicle heterogeneity, and broader driving conditions require further evaluation. Live CARLA validation of this correction remains pending.

The configured reflex delay was 0.02 s at a 0.02 s control timestep. The history stores `max(1, round(perception_delay / dt))` observations and appends the current observation before reading its oldest entry. This setting adds zero history lag. The preserved timing is relevant when interpreting human response times.

Hosted CI passed for the final evidence commits. [Bridge CI at `fedb997`](https://github.com/M-Colley/myosuite-carla/actions/runs/40729055945) passed its offline and integration jobs. [Human tests at `db886b3`](https://github.com/M-Colley/embodied-human/actions/runs/40729056025) and the [matched core benchmarks](https://github.com/M-Colley/embodied-human/actions/runs/40729056192) passed. The bridge live job was skipped.

Commands ran from the standalone `myosuite-carla` repository:

```powershell
$env:PYTHONPATH = (Resolve-Path '../embodied-human/src').Path + [IO.Path]::PathSeparator + (Resolve-Path '../myosuite-dev-review').Path
.venv/Scripts/python.exe examples/check_acceleration_tracking.py --out artifacts/actuation-improvement-2026-10-28/acceleration-tracking.json
.venv/Scripts/python.exe ../embodied-human/examples/evaluate_actuation_improvement.py --source artifacts/ngsim/ngsim-i80-cars.csv --component-report evidence/empirical-driving-2026-10-28/ngsim.json --development-report evidence/empirical-driving-2026-10-28/ngsim.json --development-report artifacts/closed-loop-calibration-2026-10-28/run/fullreport.json --development-report artifacts/closed-loop-benchmark.json --out artifacts/actuation-improvement-2026-10-28/run --development-sources 32 --test-sources 24 --seed 20261029 --development-seed 17 --test-seeds 117 118 --seconds 20 --desired-speed 16 --bootstrap 5000 --workers 3
.venv/Scripts/python.exe examples/record_empirical_trials.py --source artifacts/ngsim/ngsim-i80-cars.csv --report artifacts/actuation-improvement-2026-10-28/run/fullreport.json --out artifacts/actuation-improvement-videos --groups ngsim:1136:2 ngsim:1193:2 --base-seed 117
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe -m pytest ../embodied-human/tests -q
```


## Videos of the six test trials on 2026-10-28

All six held out NGSIM trials were replayed with their original baseline and fitted configurations. Each paired clip lasts 20 seconds at 25 fps and measures 1920 by 1080 pixels. The montage lasts 120 seconds. Its local path is `artifacts/empirical-trial-videos/held-out-trials.mp4`. Baseline appears on the left. The rejected fitted candidate appears on the right. Each panel shows the actual MyoSuite body, measured controls, and schematic recorded and simulated trajectories.

All 12 physical replays completed safely. Every replay used the original derived seed, 114 muscle body configuration, source window, desired speed, and controller parameters. The complete 201 sample time, speed, gap, and acceleration arrays and three RMSE values matched the calibration report with maximum absolute difference 0.0. The comparison tolerance was `1e-8`. Each replay executed 1,000 physics steps at 50 Hz and recorded 500 frames. The final physics endpoint remains in trajectory verification. Video sampling covers times 0 to 19.96 seconds.

The [video manifest](evidence/empirical-trial-videos-2026-10-28/manifest.json) retains all seeds, parameters, source identities, numerical errors, cleanup checks, encoder versions, and file hashes. The [encoded media checks](evidence/empirical-trial-videos-2026-10-28/encoded-media-checks.json) confirm 500 decoded frames for each profile and pair and 3,000 frames for the montage. The [contact sheet](evidence/empirical-trial-videos-2026-10-28/all-trials-contact-sheet.png) shows every paired trial at 10 seconds. The [capture archive](evidence/empirical-trial-videos-2026-10-28/capture.zip) preserves the exact recorder and command. Videos remain in the local artifact cache. These clips depict offline replays through the fitted vehicle surrogate.

```powershell
$env:PYTHONPATH = (Resolve-Path '../embodied-human/src').Path + [IO.Path]::PathSeparator + (Resolve-Path '../myosuite-dev-review').Path
.venv/Scripts/python.exe examples/record_empirical_trials.py --source artifacts/ngsim/ngsim-i80-cars.csv --report artifacts/closed-loop-calibration-2026-10-28/run/fullreport.json --out artifacts/empirical-trial-videos
```

The recorder validates original source hashes and the frozen source selection before replay. Verified clips can be resumed. The five frame schedule tests passed. Ruff and formatting checks passed. Production package code and model parameters remain unchanged.

The full bridge suite passed 459 tests and skipped four live tests in 133.46 seconds. Wheel and source builds passed. The source distribution contains the recorder, its tests, the manifest, and capture archive.

## Physical closed loop calibration on 2026-10-28

The first complete calibration executed 141 physical episodes safely. Validation selected candidate 3 with objective 1.12046, compared with baseline 1.23025. The six fresh test sources increased normalized trajectory MSE from 1.03338 to 1.16906. The paired increase was 0.13568 (95% bootstrap interval [−0.02073, 0.30352]). Mean source speed RMSE increased from 0.98997 to 1.03742 m/s. Gap RMSE increased from 4.44644 to 4.95188 m. Acceleration RMSE increased from 0.99246 to 1.00335 m/s². The candidate failed the predeclared acceptance rule. Global defaults remain unchanged.

The [summary](evidence/closed-loop-calibration-2026-10-28/summary.json), [complete report archive](evidence/closed-loop-calibration-2026-10-28/reports.zip), and [test comparison figure](evidence/closed-loop-calibration-2026-10-28/closed-loop-comparison.png) preserve the outcome. The fixed design and source code were published in human revision `cbb05bf` and bridge revision `c09b2cf` before test evaluation. Runtime hashes remained identical throughout the run. An independent calculation reproduced all training and validation distances and the paired test interval. The archive contains every executed episode, including candidates rejected during selection.

`ClosedLoopFollowingProtocol` now evaluates every fitted parameter candidate through the attentive human, MyoSuite muscles, and vehicle surrogate. It reuses one body and caches episodes by complete IDM settings, source window, and exact simulation seed. Source specific seeds remain stable across request ordering and batching. A failed, unsafe, or incomplete episode makes its objective infeasible. The compatibility function `closed_loop_following` retains its previous total trial limit and seed convention.

The companion human calibration fixes a fresh source split before simulation. It excludes the 96 tracks from the previous campaign and the additional runtime measurement track. The new design uses six training, three validation, and six test sources. Every physical episode spans the full 20 second source window. Sixteen Sobol draws fit four IDM parameters. The baseline remains a validation candidate. Speed, bumper gap, and acceleration RMSE use assumed fixed normalization scales of 1 m/s, 5 m, and 1 m/s². Trials are averaged within source before squaring normalized errors. Sources receive equal weights.

Contextual acceptance requires complete safe test pairs and a source paired bootstrap upper 95% error change below zero. The primary objective and rule are fixed before fitting. The test data never select parameters. Global defaults remain separate from contextual profiles. The fitted values describe the combined human controller and Nissan Patrol surrogate under the recorded conditions. Differences between NGSIM vehicles and the surrogate can affect these estimates.

The complete bridge suite passed 454 tests and skipped four live tests in 118.06 seconds. The human suite passed 541 tests and skipped 24 optional tests in 87.13 seconds. Ruff, formatting, and mypy passed for the bridge. Human Ruff and mypy also passed. The physical run uses MyoSuite development revision `37c8b863fe448f8fff2b29eb62a53a269b79d16f`. The implementation preserves lazy optional imports and the public CPU bridge API.

Wheel and source builds passed for both packages. Hosted checks passed for human source revision `cbb05bf` and bridge source revision `c09b2cf`. These include the matched human core benchmark comparison, integrated driving checks, and all Linux and Windows jobs. The opt in live job remained skipped. This fit still requires live CARLA evaluation.

## Empirical driving comparison on 2026-10-28

The embodied human empirical campaign processed five public datasets. DriveDNA Controlled remains pending after HTTP 403 with `GatedRepo`. The owner confirmed the access request is pending. All six sources have adapters and explicit status records. The [campaign summary](evidence/empirical-driving-2026-10-28/summary.json) records coverage, decisions, and evidence hashes. The full dataset reports are retained in embodied human's `evidence/empirical-driving-2026-10-28/reports.zip`.

The new `empirical_following` module compares the existing IDM component against recorded NGSIM states. Source tracks remain grouped across partitions. A seeded selection uses 96 of the 4,346 available tracks before splitting into 58 training, 19 validation, and 19 test sources. Training and validation use 64 parameter draws. Desired speed remains fixed at 16 m/s. Mean trial acceleration RMSE decreases from 2.823 to 1.348 m/s² on the test sources.

The physical check replays six held out leader trajectories through the actual `AttentiveDriver`, a cached MyoSuite body with 114 muscles, and the fitted CARLA 0.10 Nissan Patrol surrogate. Each source has a baseline and fitted replay with the same initial state and seed. All 12 episodes complete their 20 second windows without a collision or road departure. Speed RMSE increases from 0.8803 to 1.0177 m/s. Gap RMSE increases from 3.6497 to 4.5717 m. Acceleration RMSE increases from 0.9158 to 0.9566 m/s². The source paired speed error increase is 0.1374 m/s (95% bootstrap interval [0.0133, 0.2789]). The [complete report](evidence/empirical-driving-2026-10-28/ngsim.json) retains trajectories, configurations, source groups, seeds, and cleanup outcomes.

The candidate is rejected after the closed loop regression. The Lehtonen fixation and RightGaze allocation candidates are also rejected after test regressions. Model defaults remain unchanged. Further calibration needs a closed loop objective and fresh evaluation data. The current held out results have been inspected and cannot support another independent selection claim.

The complete bridge suite passed 434 tests and skipped four live tests in 201.02 seconds. The human suite passed 512 tests and skipped 24 optional tests. Sixteen subsequent campaign tests passed after adding runtime import provenance. Ruff, formatting, mypy, and wheel and source builds passed for the bridge. Python 3.12.13, MuJoCo 3.17.0, NumPy 2.5.4, SciPy 1.17.1, and pandas 3.0.6 were used. Actual MyoSuite imports used development revision `37c8b863fe448f8fff2b29eb62a53a269b79d16f`. Test output and JUnit records are retained beside the summary.

```powershell
$env:PYTHONPATH = (Resolve-Path '../embodied-human/src').Path + [IO.Path]::PathSeparator + (Resolve-Path '../myosuite-dev-review').Path
.venv/Scripts/python.exe -m pytest tests -q --junitxml=artifacts/empirical-driving-2026-10-28/bridge-tests.xml
.venv/Scripts/python.exe ../embodied-human/examples/evaluate_driving_data.py --inputs artifacts/empirical-driving-2026-10-28/inputs.json --out artifacts/empirical-driving-2026-10-28/final --fit --samples 64 --seconds 30 --max-following-groups 96 --closed-loop-trials 6
.venv/Scripts/python.exe -m ruff check src tests examples benchmarks
.venv/Scripts/python.exe -m ruff format --check src tests examples benchmarks
.venv/Scripts/python.exe -m mypy src/myosuite_carla --ignore-missing-imports --follow-imports=skip
.venv/Scripts/python.exe -m build
```

These empirical runs use the offline vehicle surrogate. The earlier CARLA 0.10 live results remain separate. A matching UE5.8 server and client remain unavailable.

## Local embodied human video on 2026-10-27

The local `C:/Users/localadmin/Desktop/embodied-human` project drove a live CARLA 0.10.0 vehicle through `AttentiveDriver`. Two independent 12 second episodes used seed 0 and the SuRT visual search task. The recording combines the CARLA chase camera, MuJoCo body, measured controls, gaze state, and task display. The resulting local video is `artifacts/embodied-human-live/embodied-human-carla-0.10.mp4` (26 seconds, 1920 by 1080 pixels, 25 frames per second). Each episode starts with a one second title card.

The [evidence manifest](evidence/embodied-human-0.10-video.json) identifies the actual import paths, source hashes, revisions, versions, runtime build metadata, video checksum, and measured outcomes. The [recording archive](evidence/embodied-human-0.10-recordings.zip) contains both complete frame reports, CSV recordings, source patches, the exact recording script, failure evidence, and cleanup records. The recording script is preserved in commit `f578745452ea0ec24dda7f396280b4c5f5adfcdc`. Subsequent changes handle fractional episode durations, label head angular velocity explicitly in radians per second, and include resolved vehicle footprints directly in the JSON report. A live 2.01 second request completed 101 simulation frames in 2.02 seconds after this correction.

The server and Python client both reported `0.10.0`. The runtime was `C:/Users/localadmin/Desktop/Carla-0.10.0-Win64-Shipping`. Its `VERSION` file identifies CARLA revision `ada75f920642e18cace0a9f85ecf9d4077ddb531`, content revision `a32a1930bc319caba3e0cde845e46e23b9136e81`, and Unreal revision `6cf20383302899026a5e777219ba4206afe47d38`. This runtime uses UE5.5. MyoSuite used development base `230f198458b501c423a0892b78da60419ffc49a3` with the fatigue correction in `37c8b863fe448f8fff2b29eb62a53a269b79d16f`. The human source used base `ff631bf40a8feaee653966cdde6cd032ad3d1495` with the local head sensing correction. Its source patch and hashes are retained in the archive.

Actual commands from the repository root were:

```powershell
$runtime = 'C:/Users/localadmin/Desktop/Carla-0.10.0-Win64-Shipping'
Start-Process -FilePath "$runtime/CarlaUnreal.exe" -WorkingDirectory $runtime -ArgumentList '-RenderOffScreen','-nosound','-unattended','-notrace','-quality-level=Epic','-ResX=1280','-ResY=720','-carla-rpc-port=2000' -WindowStyle Hidden
$env:PYTHONPATH = (Resolve-Path '../myosuite-dev-review').Path
.venv/Scripts/python.exe examples/record_embodied_human.py --human-repo C:/Users/localadmin/Desktop/embodied-human --fast --scenario lane_change --seconds 12 --task surt --seed 0 --spawn 105 --output artifacts/embodied-human-live/lane-change.mp4 --record artifacts/embodied-human-live/lane-change-recording
.venv/Scripts/python.exe examples/record_embodied_human.py --human-repo C:/Users/localadmin/Desktop/embodied-human --fast --scenario lead_brake --seconds 12 --task surt --seed 0 --spawn 105 --output artifacts/embodied-human-live/lead-brake.mp4 --record artifacts/embodied-human-live/lead-brake-recording
```

Both episodes completed 600 consecutive simulation frames at 50 Hz. Each camera frame matched the corresponding vehicle frame. Every applied throttle, brake, and steering control matched its command within `1e-5`. The fast body configuration retained 114 muscles and received vehicle loads. CARLA collision sensors recorded zero contacts. The footprint monitor recorded zero collisions and zero violations of the configured road corridor. All actors and captured world settings were restored. A final RPC probe confirmed an empty vehicle and sensor set and asynchronous simulation. The server processes started for this recording were then stopped.

| Measured outcome | Lane change response | Lead braking |
| --- | --- | --- |
| Final speed | 8.670 m/s | 0.653 m/s |
| Final lateral target error | 0.787 m | 0.071 m |
| Maximum absolute lateral target error | 3.217 m | 0.106 m |
| Minimum bumper gap | No lead vehicle | 2.659 m |
| Peak measured brake input | 0.0145 | 0.1691 |

The lane change retained a residual error at episode end. Its lateral position changed from approximately 0 m to minus 2.713 m against a minus 3.5 m target. Its footprint still crossed the assumed adjacent lane boundary at 12 seconds. In the braking episode, the lead began braking at 4 seconds. Ego speed decreased from 7.826 m/s at that event to 0.653 m/s at episode end. The vehicle remained moving. These results warrant a comparison across multiple seeds with and without the secondary task before changing driver parameters.

Road perception used the human project's parametric geometry interface. The chase camera provided the video output. The lead actor followed a scripted trajectory. Gaze came from the attention model, and the MuJoCo head remained posture constrained. Road departure checks used a configured corridor of plus or minus 5.25 m. These results establish seeded integration behavior. Comparison with measured human driving remains required for human validity. UE5.8 live validation remains pending.

The first camera attempt failed after one frame because a `sensor_tick` of 0.02 seconds skipped a capture. A zero interval now requests capture on every simulation tick. The retained failed report records the camera timeout and successful cleanup. A separate two second recording passed 100 aligned frames after the correction. The full bridge regression suite then passed 421 tests with four opt in live tests skipped. Ruff, mypy, and both distribution builds passed. The two video episodes provide the separate live evidence.

## Scientific corrections on 2026-10-27

Version 0.1.1 implements the three scientific corrections identified in the integration review. Vehicle contact uses oriented planar rectangles through Shapely 2.2.0. `VehicleFootprint` records length, width, local centre and local yaw. CARLA actors provide resolved bounding boxes. Events, terminal states and penalties share the geometric collision flag. The lead actor receives its next frame pose before the tick. Front trajectories and resolved projected lengths preserve bumper gaps during following analysis.

`VehicleMotion.acceleration_at` computes reference acceleration, tangential acceleration, centripetal acceleration, Coriolis acceleration and relative point acceleration. Embodied human sensing evaluates this expression at the head centre of mass. The configured seat offset locates the vehicle reference point. Analytic checks cover angular acceleration, constant yaw rate, relative translation, head rotation, head centre of mass offsets and pitched or rolled vehicle frames. The body load model retains its documented omission of Coriolis forces and segment rotational inertia.

Paired evaluations retain original source identities through `FollowingTrial.source_group`, scenario replay, resampling, windows and NPZ schema 2. Older archives remain readable. Shared grouping keeps each original source together across human and simulated populations. Evaluation reports retain source identities, fold assignments, classifier seeds and bootstrap settings. Paired intervals resample source means. Invalid alignment and insufficient independent sources raise errors.

The final bridge suite reports **421 passed and 4 live tests skipped** ([output](evidence/scientific-2026-10-27-bridge.txt), [JUnit](evidence/scientific-2026-10-27-bridge.xml)). The minimum MuJoCo 3.6 suite reports **69 passed** ([output](evidence/scientific-2026-10-27-minimum.txt)). The isolated embodied human suite reports **452 passed and 24 optional tests skipped** ([output](evidence/scientific-2026-10-27-human.txt), [JUnit](evidence/scientific-2026-10-27-human.xml)). Ruff, formatting, mypy, the Python 3.10 mypy target and both package builds pass. The [environment record](evidence/scientific-2026-10-27-environment.json) includes source hashes and versions. The environment uses the MyoSuite `dev` revision and fatigue fix recorded below. Embodied human includes current `main` revision `ff631bf40a8feaee653966cdde6cd032ad3d1495`.

Lead relevance uses lateral footprint extents and forward ordering in lane coordinates. The 100 seed default sampler check retains every same lane lead around curves. World polygons determine contact. This separation preserves both curved road following and adjacent lane passing.

Hosted CI for the earlier bridge revision exposed platform differences in MuJoCo enum comparisons and NumPy typing. Recording now converts joint and actuator enums to builtin integers. A regression preserves both expected coordinates and muscle arrays under int convertible enum objects. Percentile spread uses indexed array elements. The Python 3.10 type target passes.

The next hosted run passed Windows Python 3.13, Linux Python 3.14 and the combined embodied human job. Its Python 3.10 job exposed a scikit-learn 1.7.2 partition with one population missing from a test fold. Independent comparisons now stratify unique source groups with `StratifiedKFold`. Shared paired comparisons use `StratifiedGroupKFold`. The original failure reproduces with scikit-learn 1.7.2, and 15 corrected comparison and archive tests pass ([probe](evidence/scientific-2026-10-27-sklearn-1.7.2.txt), [tests](evidence/scientific-2026-10-27-sklearn-1.7.2-tests.txt)).

The hosted run for `c74152f` passes every runtime test job. Its Python 3.10 type check exposes a NumPy 2.2.6 annotation that infers a scalar percentile result. The percentile result now passes through `np.asarray` before indexing. An isolated CPython 3.10.20 environment with NumPy 2.2.6 and mypy 2.4.0 reproduces the earlier error and passes all 23 source files after the correction ([before](evidence/numpy-2.2-typing-before.txt), [after](evidence/numpy-2.2-typing-after.txt)). The 15 focused tests pass, and every feature remains identical across ten seeded signal cases ([tests](evidence/numpy-2.2-typing-tests.txt), [numerical comparison](evidence/numpy-2.2-typing-numeric-parity.txt)). Ruff, formatting and both distribution builds pass.

```powershell
artifacts/typing-numpy226-review/venv/Scripts/python.exe -m mypy src/myosuite_carla --python-version 3.10 --ignore-missing-imports --follow-imports=skip --cache-dir artifacts/typing-numpy226-review/mypy-cache
```

The final commands were run from this repository, with the human suite run from its isolated sibling worktree:

```powershell
$env:PYTHONPATH = (Resolve-Path '../myosuite-dev-review').Path
.venv/Scripts/python.exe -m pytest tests -q --junitxml=test-results/scientific-improvements-suite.xml
.venv-min/Scripts/python.exe -m pytest tests/test_scenario.py tests/test_carla_scenario.py tests/test_driving_env.py tests/test_vehicle_loads.py -q
.venv/Scripts/python.exe -m ruff check src tests examples
.venv/Scripts/python.exe -m ruff format --check src tests examples
.venv/Scripts/python.exe -m mypy src/myosuite_carla --ignore-missing-imports --follow-imports=skip --python-version 3.10
.venv/Scripts/python.exe -m build
```

UE5.8 live validation failed before any scenario ran. The local command returned connection refused at `127.0.0.1:2000` ([attempt](evidence/scientific-2026-10-27-ue58-attempt.json)). The [preflight](evidence/scientific-2026-10-27-ue58-preflight.json) records no listener and missing CARLA project binaries. The prepared engine is 5.8.0 at `0703595a`, and the CARLA source is `ee5859b4`. The installed client is the earlier 0.10.0 wheel. A matching UE5.8 server and client remain required. The [acquisition record](evidence/scientific-2026-10-27-runtime-acquisition.json) retains the official release and workflow checks.

```powershell
.venv/Scripts/python.exe examples/validate_carla.py --host 127.0.0.1 --port 2000 --timeout 5 --target-ref ue58-dev --build-ref unavailable --output artifacts/scientific-ue58-live-attempt.json
```

## Integration review on 2026-10-27

The review used Windows, CPython 3.12.13, MuJoCo 3.17.0, NumPy 2.5.4, myo-sim 0.2.3 and Stable-Baselines3 2.9.0. MyoSuite was loaded from current `dev` commit `230f198458b501c423a0892b78da60419ffc49a3` with the fatigue reset fix in commit `37c8b863fe448f8fff2b29eb62a53a269b79d16f` ([upstream PR 575](https://github.com/MyoHub/myosuite/pull/575)). The sibling revisions were embodied-human `9d38317ec9f0e07c5a393212ab5d8fae210f5ac8` and embodied-ui `605862bd551401bfce91afb4afcf280b2bef98fd`.

The final bridge suite reports **372 passed and 4 live tests skipped** ([output](evidence/review-2026-10-27-bridge.txt), [JUnit](evidence/review-2026-10-27-bridge.xml)). The embodied human driving suite reports **5 passed** ([output](evidence/review-2026-10-27-human.txt), [JUnit](evidence/review-2026-10-27-human.xml)). Ruff, formatting, mypy and both distribution builds pass. The [environment record](evidence/review-2026-10-27-summary.json) includes dependency versions, source hashes and sibling revisions. CI now runs the bridge with the optional interface and training dependencies alongside these pinned embodied human and embodied UI revisions.

The fixes refresh derived MuJoCo state after each driver period, preserve button hold duration across repeated reads, reject malformed actions and invalid task distances, reset vehicle adapters, align lead placement with reported gap, support custom surrogate knots and TD3 cloning, preserve the requested style window and use the actual reflex evaluation baseline. Both live examples now release resources after setup failures. Lane sampling rejects traversal distances that would prevent progress.

The upstream fatigue regression mutated caller supplied arrays during stepping. It also failed on readonly arrays and changed repeated seeded episodes. All three regression cases pass after copying the reset vector. MyoSuite's focused fatigue, wrapper, reset and noise suites report 270 passed, 10 skipped and 6 expected failures. All applicable precommit hooks pass. Its required model builder, CPU terms, fragment, parity and registry suite reports 312 passed, 2 skipped, 4 expected failures and 4 identical parity failures before and after the fix. The existing failures are `myoChallengeBaodingP2-v1`, `myoChallengeRelocateP1-v0`, `myoHandReorient8-v0` and `myoLegRoughTerrainWalk-v0`.

The local commands use a separate MyoSuite worktree. Its source takes precedence over the existing editable installation:

```powershell
$env:PYTHONPATH = (Resolve-Path '../myosuite-dev-review').Path
.venv/Scripts/python.exe -m pytest tests -q --junitxml=test-results/review-dev-suite.xml
.venv/Scripts/python.exe -m pytest ../embodied-human/tests/test_driving.py -q --junitxml=test-results/review-embodied-human.xml
.venv/Scripts/python.exe -m ruff check src tests examples
.venv/Scripts/python.exe -m ruff format --check src tests examples
.venv/Scripts/python.exe -m mypy src/myosuite_carla --ignore-missing-imports --follow-imports=skip
.venv/Scripts/python.exe -m build
```

Five focused tests pass with the minimum MuJoCo 3.6.0. They cover derived state consistency in both driver presets, pedal isolation and steering in both directions. No live CARLA server was started for this review. The four live tests remain disabled. UE5.8 runtime validation remains pending.

The subsequent scientific corrections address vehicle footprints, rotational head acceleration and shared source grouping. Their implementation and validation are recorded above.

## Earlier validation

Validated locally on Windows on 2026-10-23, with the researcher features below
validated on 2026-10-24. The CARLA source
contract is `ue58-dev` commit `defabe35d1ad47c4231d4f7fb1f4e46ac2e08ec5`;
see [COMPATIBILITY.md](COMPATIBILITY.md).

This record accompanies Mark Colley's standalone `myosuite-carla` repository.
The initial offline results below were obtained before extraction from the
MyoSuite worktree; the commands use the equivalent standalone root layout.

**Recorded live result: 312 passed, no skips, 94% statement coverage** against an
actual CARLA **0.10.0 / Unreal Engine 5.5** server (CPython 3.12.13, NumPy
2.5.4, MuJoCo 3.17.0); see
[researcher features](#researcher-features-loads-recording-surrogate-task-and-conditions).
The previous result was **262 passed, no skips, 97% statement coverage** on the
second PC (NumPy 1.26.4, the package's `cp312-win_amd64` wheel).
It includes a live drive in which **one MyoSuite full body operates every
control**; see [full-body drive](#one-myosuite-full-body-operates-every-control).
The earlier first-PC result was **243 passed, no skips, 97% statement coverage**
with Python 3.12.10. This is supplementary live validation; **UE5.8 runtime
compatibility is still unproven**.
See [current JUnit results](evidence/deep-full-suite.xml),
[extended live checks](evidence/deep-live-session.json), and
[runtime acquisition](RUNTIME_STATUS.md). The same live result was reproduced
on a **second physical Windows PC**; see
[second-PC reproduction](#second-physical-pc-reproduction).

The final offline suite also passes **240 tests, 3 live tests skipped** on the
minimum supported MuJoCo 3.6.0; see
[minimum-version results](evidence/deep-minimum.xml). With the full-body driver,
the second PC's offline suite passes **258 tests, 4 live tests skipped** on
both MuJoCo 3.17.0 and the minimum 3.6.0 with NumPy 2.5.4
([3.6.0 JUnit](evidence/ue55-min-mujoco-3.6.xml)). Checking 3.6.0 found two
full-body incompatibilities, both now fixed: joint-equality data has 11 values
rather than 12, and `MjSpec.body(name)` misses bodies in attached specs. Ruff lint and
format checks, mypy and wheel/sdist builds pass.

Before the live-delivery fixes, the standalone suite passed **142 tests** under
both MuJoCo 3.6.0 and 3.16.0 with the live test skipped and **87%** coverage. See the saved
[offline test output](evidence/offline-mujoco-3.16.txt).
The [MuJoCo 3.6 output](evidence/offline-mujoco-3.6.txt) records the minimum-version run.
Focused input and bridge tests also pass on local Python 3.14.6. A regression
test reproduces and guards against the NumPy/pybind enum equality failure found
by Linux Python 3.14 CI; joint-type validation now compares builtin integers.

## Researcher features: loads, recording, surrogate, task and conditions

Validated on 2026-10-24 on the first PC against the downloaded **CARLA 0.10.0
/ UE5.5** package started with `-nullrhi -nosound -unattended -notrace
-carla-rpc-port=2000` (Town10HD_Opt, `vehicle.nissan.patrol`). Installing
`opensim==4.6`, `mcap` and `pyarrow` upgraded NumPy from 1.26.4 to 2.5.4;
`pip check` reported no conflicts and the suite passed before and after. An
unrelated TD-MPC2 training job ran on the same machine throughout, so timings
are conservative.

**Live full-body drive with vehicle loads.** All **13 checks** pass for the
default configuration and for `--fast`, and again inside the live suite
([compact evidence](evidence/ue55-fullbody-loads.json), every tenth frame). The
new check is that a second switch press releases the parking brake. Every run
restored world settings and actors; CARLA's gearbox reported reverse and gear
changes at most 3 and 2 frames late. Commands:

```powershell
python examples/validate_fullbody.py --host 127.0.0.1 --timeout 30 --target-ref 0.10.0 --build-ref 0.10.0 --output artifacts/ue55-fullbody-loads.json --record artifacts/ue55-fullbody-loads --formats csv,opensim,arm_force,parquet,mcap
python examples/validate_fullbody.py --host 127.0.0.1 --timeout 30 --target-ref 0.10.0 --build-ref 0.10.0 --fast --output artifacts/ue55-fullbody-fast.json
```

**Live suite.** With the environment variables of the earlier live runs
(`CARLA_BRIDGE_LIVE=1`, host `127.0.0.1`, target and build ref `0.10.0`),
`python -m pytest tests --cov=myosuite_carla` passed **312 tests with zero
skips and 94% statement coverage**
([JUnit](evidence/ue55-loads-live-suite.xml), [output](evidence/ue55-loads-live-suite.txt)).
`carla_scenario.py` is exercised only by the live scenario runs below. On the
minimum MuJoCo **3.6.0** (`.venv-min`, NumPy 2.5.4) the offline suite passed
**306 tests, 6 skipped**: the 4 live tests and the Parquet/MCAP and OpenSim
round trips, whose optional packages are not installed there
([JUnit](evidence/ue55-loads-mujoco-3.6.xml)).
Ruff lint and format, mypy and wheel/sdist builds pass.

**Recording interoperability on the live drive.** The 1,149-frame recording
was read back with each format's own reader: OpenSim 4.6 `TimeSeriesTable`
(122 coordinates in degrees, 416 muscle forces equal to the CSV), pandas
Parquet (1,149 x 1,020), the `mcap` reader (four topics of 1,149 messages) and
the arm_force_driving manifest (schema 1, its eight columns, CARLA geolocation).
File sizes and SHA-256 are in the evidence.

**Vehicle surrogate.** `examples/identify_vehicle.py` drove 97 designed
segments (launches, pedal and hand-brake stops, reverse, steering sweeps at
2-10 and 8-14 m/s) from rest on straight roads; 8 steering segments with a
collision or curb strike were discarded. `examples/fit_vehicle_model.py`
fitted seeds 0 and 3 (319 s) and evaluated open-loop rollouts on seeds 1, 2 and
4 (526 s), compared with constant-velocity extrapolation
([report](evidence/ue55-vehicle-surrogate.json), [data](evidence/ue55-vehicle-sysid.zip)):

| Held-out set | Speed RMSE | Yaw-rate RMSE (peak) | Position error at 3 s | Constant velocity at 3 s |
| --- | --- | --- | --- | --- |
| All 60 segments | 0.53 m/s | 0.76 deg/s (5.6) | 0.45 m | 5.99 m |
| Launches | 0.74 m/s | 0.04 deg/s | 0.52 m | 3.51 m |
| Steering 2-10 m/s | 0.29 m/s | 2.23 deg/s (18.1) | 0.28 m | 8.09 m |
| Steering 8-14 m/s | 0.51 m/s | 0.69 deg/s (2.9) | 0.62 m | 10.37 m |
| Reverse | 0.04 m/s | 0.00 deg/s | 0.06 m | 0.86 m |

Steering is identified from 2.4 to 13.6 m/s (5th-95th percentile) and reverse
up to throttle 0.53; table knots without data hold the nearest identified
value. On the muscle-driven CARLA drives (scenarios and every full-body phase)
the 3 s error is 0.20 m against 1.74 m for the lane change and 0.19 m against
0.51 m for the takeover. It is worse than the baseline (1.27 m against 0.22 m)
for lead-vehicle braking, which starts at a steady 12 m/s right after CARLA's
teleport-to-speed transient. Launches from rest at light throttle are the
weakest case (full-body `throttle` phase: 0.59 m/s RMSE at 1.1 m/s peak),
because CARLA engages the drive with a delay below 1 m/s.

**Scenarios on both backends.** The reflex driver drove each scenario through
the muscles on the surrogate and on CARLA (spawn 105, two same-direction
lanes, 170 m straight), with no collision and no off-road event
([evidence](evidence/ue55-scenarios.json)):

| Scenario | Metric | CARLA | Surrogate |
| --- | --- | --- | --- |
| Lead vehicle brakes 12 to 0 m/s at 4 m/s^2 | Minimum gap / TTC | 1.91 m / 2.71 s | 2.08 m / 2.69 s |
| Takeover request at 5 s | Driver takeover time | 3.00 s | 3.00 s |
| Lane change, 3.5 m left | Lateral error RMS / maximum | 0.53 / 1.42 m | 0.52 / 1.38 m |

Two scenario defects were found only live and fixed: a lane change at a spawn
with no drivable left lane mounted the curb (the script now refuses such
spawns), and CARLA reports the teleport-to-speed velocity jump as a 594 m/s^2
one-frame acceleration, which the body loads turned into a 1,000 N reflex
event; `teleport` now ticks once more before the episode starts.

**Defects found while adding vehicle loads.**

- Under gravity a fingertip pressing a bottomed button rolls off it after 1 to
  7 s; neither intrinsic co-activation nor friction removed this, so reverse
  and the parking brake became latched switches pressed briefly, as in
  production cars.
- Large steering motions pushed the left index into the parking-brake switch,
  and in the fast preset the right index into the gear paddle, so CARLA
  selected manual gear 1 early and refused reverse. Switches now need a 0.2 s
  hold (reverse also the brake pedal) and paddle pulls a 0.1 s hold.
- The reflex driver's lane keeping keeps a 0.57 Hz steering oscillation of
  0.0027 normalized steer (2.8 cm lane-position SD); it is negligible
  physically but present without any noise.

**Performance.** The fast preset keeps 114 of 416 muscles and steps at 2 ms
([parity](evidence/fullbody-parity.json), 400 control periods):

| Variant | Real-time factor | Speed-up | Largest continuous control difference |
| --- | --- | --- | --- |
| 416 muscles, 1 ms (reference) | 2.33 | 1.00 | - |
| 114 muscles, 1 ms | 2.94 | 1.26 | 0.029 steer |
| 416 muscles, 2 ms | 4.61 | 1.98 | 0.020 brake |
| 114 muscles, 2 ms (`fast()`) | 5.76 | 2.47 | 0.030 steer |

Boolean and gear channels are identical in every variant. Converting the
vehicle motion once per control period and precomputing excitation indices
raised the reference from 1.93 to 2.33 times real time with identical results.
Batched rollouts of `make_driving_env` in `AsyncVectorEnv` reach 226 steps per
second in one process and 380, 774 and 973 with 2, 4 and 8 workers
([scaling](evidence/vector-rollout.json)).

**Human data.** `examples/compare_human.py` read
`combined_eye_and_driving_df.csv` (10 participants, 3 drives each) and wrote
aggregates only ([report](evidence/human-comparison.json)). The data cannot
support a control comparison: logged steering has 174 distinct values, and in
98.3% of 10 s lane-keeping windows steering and acceleration are constant;
the front-vehicle distance is held for long stretches; human speeds are 20-36
m/s (5-95%), above the surrogate's identified range. The script therefore
reports no feature-based AUC. A first run without the adequacy check gave a
model-vs-human AUC of 0.995 that would have been misleading. The toolkit's
features and AUCs are verified on synthetic data in `tests/test_human_comparison.py`.

## Mix and match with embodied-ui

Run on 2026-10-24 on the first PC with embodied-ui 0.1.0 (commit `aa08385`),
MuJoCo 3.17.0, Python 3.12.13 and the CARLA 0.10.0 / UE5.5 package started
with `-nullrhi -nosound -unattended -notrace -carla-rpc-port=2000`.

**Offline.** `tests/test_interfaces.py` (6 tests) passes:

- Unity-convention telemetry converts to CARLA's frame: location, velocity,
  acceleration, yaw, and a left turn's negative yaw rate.
- The vehicle session detects clock slips.
- A servo fingertip on an embodied-ui pedal drives the fitted surrogate
  through `VehicleSessionEngine`.
- `interface_hook` sets both blinkers for `lights.hazard` and feeds the light
  state back to a lamp.
- Devices compose into the fast full-body driver, mounted on
  `cockpit_steering_body`, and are read once per period.
- The driver's only applied forces stay the wheel feel and the devices' own
  degrees of freedom.

The full offline suite passes: 332 passed and 4 live tests skipped.

**Live.** `examples/drive_with_interface.py --backend carla --seconds 6`
([report](evidence/ue55-interface-hazard.json)) ran as follows:

- **Setup:** the full-body driver (fast preset) carried an embodied-ui hazard
  toggle switch and a lamp on its steering-wheel hub. It drove Town10HD_Opt
  spawn 105 in `vehicle.nissan.patrol` with the reflex driver through its
  muscles, for 300 periods in 3.18 s
  wall time.
- **The switch:** it was flipped by setting its joint at 2.0 s, because no
  motor program reaches it. Its debounced state read 1 from
  2.02 s.
- **CARLA's lights:** the bridge hook set the hazard lights. CARLA reported
  light state 48 (left and right blinkers) at the end, and the lamp showed
  its on colour from that reported state.
- **Driving:** the vehicle reached 8.143 m/s with no
  collision or off-road termination.

## Policy training pilots

Run on 2026-10-24 on the first PC with Stable-Baselines3 2.9.0, PyTorch
2.14.1 (CPU build), Gymnasium 1.2.3 and NumPy 2.5.4, while an unrelated
TD-MPC2 job used the GPU.

**Human data.** `examples/download_ngsim.py` downloaded the NGSIM I-80 car
trajectories (US DOT FHWA, CC BY-SA 3.0, https://doi.org/10.21949/1504477;
4,377,903 rows, query and SHA-256 in
[the aggregate summary](evidence/ngsim-i80-following-summary.json)). The data
stay in `artifacts/`. Smoothed with a Savitzky-Golay filter, they give 8,878
car-following trials of 20 s from 4,346 drivers (speeds 1.7-10.8 m/s, 5th-95th
percentile; median time headway 1.98 s), split 70/30 by driver. Simulated
drives pass through the identical 10 Hz processing. Pilot 1 used an earlier
time grid that dropped the last sample of some windows (8,891 trials); its
held-out bank therefore differs slightly from pilots 2 and 3.

**Setup common to all pilots.** `examples/train_policy.py` trained PPO for
1,001,472 steps with 6 workers in about 30 minutes each. The policy adds a
residual to the reflex driver's desired acceleration (up to 2 m/s^2) and steer
(up to 0.2), executed by its proprioceptive loops and the muscles of the fast
preset on the vehicle surrogate. Other settings:

- curriculum over curved free roads, NGSIM-leader following, lead braking,
  lane changes and takeovers; every stage was unlocked by 168,000 steps;
- surrogate parameters perturbed by up to 10% per episode;
- per-episode takeover times from the meta-analytic lognormal;
- the trial-level style reward from training drivers only.

`examples/evaluate_policy.py` ran 10 paired episodes per stage, with policy
and reflex driver on the same seed, plus 120 held-out NGSIM drivers.

**What changed between pilots.**

- Pilot 1: its car-following speed term aimed at the 16 m/s free-road target,
  and the style reward (weight 0.5) came once per 20 s episode, nearly
  discounted away at gamma 0.995.
- Pilot 2: the desired speed behind a lead became `min(target, (gap - 2 m) /
  1.6 s)`, as in the Intelligent Driver Model equilibrium, and the style
  reward is paid every 5 s with weight 2.
- Pilot 3: additionally, the action passes a first-order low-pass filter
  (0.3 s), with the filter state in the observation.

All three pilots completed every evaluation episode without collision or
leaving the road. Task-return difference, policy minus reflex driver, with
paired-bootstrap 95% intervals (evaluated under pilot 2's corrected reward;
training penalties excluded):

| Stage | Pilot 1 | Pilot 2 | Pilot 3 |
| --- | --- | --- | --- |
| Free road, curved | -22.3 [-25.4, -19.3] | -7.1 [-9.2, -4.0] | -0.1 [-5.2, +3.1] |
| Following a random leader | -9.1 [-15.7, -0.8] | -43.1 [-50.2, -36.0] | +0.5 [-3.1, +4.3] |
| Lead brakes | -13.5 [-15.5, -10.2] | -39.4 [-46.2, -32.1] | +1.3 [-1.2, +3.1] |
| Lane change | -2.2 [-12.9, +7.3] | -4.9 [-10.8, +5.1] | +3.6 [-1.6, +10.6] |
| Takeover | -11.5 [-13.3, -9.8] | -6.7 [-8.0, -5.0] | +3.6 [+2.0, +5.7] |
| Held-out NGSIM leaders | -10.9 [-12.3, -9.6] | -22.7 [-27.3, -19.3] | -1.6 [-4.8, +0.2] |

Human-likeness on 120 held-out drivers following their own recorded leaders
(policy / reflex driver):

| Run | Judge AUC | Human floor | Features with overlap >= 0.60 | Gap RMSE vs. the human | Gap RMSE difference [95% CI] |
| --- | --- | --- | --- | --- | --- |
| Pilot 1 | 0.983 / 0.957 | 0.491 | 3 / 4 of 8 | 4.20 / 3.96 m | +0.25 [+0.16, +0.35] m |
| Pilot 2 | 0.985 / 0.932 | 0.455 | 2 / 5 of 8 | 4.71 / 3.17 m | +1.54 [+1.15, +1.95] m |
| Pilot 3 | 0.937 / 0.932 | 0.455 | 6 / 5 of 8 | 3.47 / 3.17 m | +0.30 [+0.15, +0.55] m |

Findings:

- **Pilots 1 and 2 were worse than the reflex driver.** The unfiltered 50 Hz
  residual made car following jerky: acceleration SD 1.21 and 1.17 m/s^2
  against 0.76 for humans. The style reward's log-odds stayed between -2 and
  -4 throughout pilot 2.
- **Pilot 3 matches the reflex driver.** Low-pass filtering brought the
  acceleration SD to 0.75 m/s^2. Task return does not differ significantly
  from the reflex driver's in five stages, is better on takeovers, and lane
  error falls in four of six.
- **Human-likeness did not improve beyond the reflex driver.** Judge AUC is
  0.94 against a 0.46 floor, and the gap error against the matched human is
  0.30 m larger.
- **Limits of the evidence.** These are single-seed pilots of 1 M steps;
  claims about learned human-likeness need longer training, several seeds and
  a reward-weight study.

**Transfer to CARLA.** With the CARLA 0.10.0 / UE5.5 server on `-nullrhi`,
`examples/drive_scenario.py --policy artifacts/runs/demand_ppo_pilot3 --fast`
drove the three scenarios on Town10HD_Opt spawn 105 through the muscles, with
the reflex driver on the same preset for comparison
([evidence](evidence/ue55-policy-scenarios.json)). There was no collision and
no off-road event, and the world was restored each time:

| Scenario | Metric | Policy | Reflex driver |
| --- | --- | --- | --- |
| Lead brakes 12 to 0 m/s | Minimum gap / TTC | 2.23 m / 1.95 s | 1.91 m / 2.71 s |
| Takeover request at 5 s | Takeover time | 3.00 s | 3.00 s |
| Lane change 3.5 m left | Lateral error RMS / maximum | 0.50 / 1.34 m | 0.54 / 1.41 m |

Learning curves, curricula and full evaluations:
[pilot 1](evidence/training-pilot1.json), [pilot 2](evidence/training-pilot2.json),
[pilot 3](evidence/training-pilot3.json). Model weights stay in `artifacts/`.

With the training code the offline suite passes **326 tests, 4 live tests
skipped** (MuJoCo 3.17) and **319 tests, 7 skipped** on MuJoCo 3.6.0, where
Stable-Baselines3 and the optional exporters are not installed. Ruff, mypy and
the wheel/sdist build pass. The live suite was not re-run after the training
code was added; its 312-test result above predates it, and its live tests do
not exercise the training modules.

## Deeper review, fault testing and performance

The same fresh Python 3.12 environment was used for a further independent audit.
The full live-enabled suite passed **243 tests with zero skips and 97% coverage**
in 65.07 seconds. The minimum-version environment (Python 3.13, MuJoCo 3.6.0)
passed **240 tests**, with the three explicit live-server tests skipped.
Ruff lint/format, source mypy and wheel/sdist builds also pass.

Confirmed fixes include:

- An inherited MuJoCo joint margin generated **46.1% brake input at rest**,
  without muscle excitation/contact. Cockpit joints now explicitly use zero
  margin, preserving the host model's own joint settings.
- NumPy integer quaternion arithmetic could overflow and accept a non-unit
  quaternion. Configuration values now become finite builtin floats and
  immutable tuples before arithmetic; later caller mutations cannot alter them.
- Bound input readers now reject data from a different compiled model before
  accessing arrays or native contact-force functions. Contact sums also reject
  overflow, even when individual contact values are finite.
- Nonfinite CARLA feedback is rejected before controls/ticking. Failed public
  snapshot reads brake and invalidate the session. Initial world-RPC failures
  release only explicitly owned vehicles and preserve the original error.
- Boolean ownership/ticking flags and CARLA's signed 32-bit substep field are
  checked before use. Failed reset feedback export leaves the wrapper guarded;
  cleanup preserves driver failures while retaining session cleanup errors.
- Telemetry vectors are detached immutable tuples. Primitive serializers avoid
  recursive dataclass copying, and speed uses overflow-resistant `math.hypot`.

The [extended actual-server report](evidence/deep-live-session.json) records
**1,200 consecutive real MyoSuite muscle/contact frames**, or 24 simulated
seconds, twice during this review. Maximum accumulated clock drift was
**0.536 microseconds**, and maximum requested/applied control error was
**2.96e-8**. The second-client test advanced the world independently, verified
that public `snapshot()` detected the frame gap and invalidated the session,
then observed full emergency braking in a subsequent streamed frame. Each
test destroyed its vehicle and restored all recorded settings and actor IDs.
This stress test checks timing, command delivery and finite state; it does not
assess collision avoidance or driving policy quality.

The independent [physical acceptance report](evidence/deep-live-physical.json)
also passes acceleration, braking and steering. The [final server probe](evidence/deep-runtime-final-probe.json)
shows no remaining vehicles and restored asynchronous settings. The server
processes started for this review were stopped. These live runs used the
downloaded **CARLA 0.10.0 / UE5.5** package; **UE5.8 remains untested live**.

Run the repeatable CPU serialization benchmark with:

```powershell
python benchmarks/serialization.py --output artifacts/serialization.json
```

Its [recorded interleaved measurements](evidence/serialization-benchmark.json)
alternate current functions and the previous recursive implementation under
the same machine load, seven repetitions of 20,000 calls. Complete frame
payload serialization measured **12.05 -> 1.02 microseconds**, approximately
**11.8x faster**, with equal payloads. This measures serialization CPU time;
CARLA rendering/network/physics performance is outside that measurement.

Further CARLA `ue58-dev` fixes were submitted under M-Colley:

- [PR #9994](https://github.com/carla-simulator/carla/pull/9994): successful
  metadata-only wheels, generated paths with spaces and a client-only build
  requesting Boost.Python while disabling it. Actual CMake templates
  build/import native fixture wheels; three packaging tests, two dependency
  selection tests and [Linux/Windows CI](https://github.com/M-Colley/carla/actions/runs/39933137062) pass.
- [PR #9995](https://github.com/carla-simulator/carla/pull/9995): invalid atomic
  compare-exchange failure ordering, corrected without changing object layout.
- [PR #9996](https://github.com/carla-simulator/carla/pull/9996): completed and
  timed-out future waiters retained objects and received redundant publications.
  Registration now lasts only for an active wait. Mutable/const lvalue
  exceptions also compile and retain owned copies. The private class layout
  changes, so LibCarla and consumers must be rebuilt together.
- [PR #9997](https://github.com/carla-simulator/carla/pull/9997): sensor listener
  queries raced subscriber changes, ROS visibility and forced activity;
  Dispatcher ROS methods also raced its stream map. One atomic reason mask and
  the existing map mutex preserve the prior visibility/reset rules.
- [PR #9998](https://github.com/carla-simulator/carla/pull/9998): the native RPC
  test exhausted empty polls and then hung joining a client still awaiting
  service; a TCP test connected to the wildcard bind address on Windows.
  Bounded elapsed-time waits, guaranteed cleanup and a loopback fixture fix
  both failures. Each corrected case passes five repeated executions. The
  Python version test now checks installed wheel metadata instead of requiring
  reachable Git tags; original failure and actual-module success are recorded.
- [PR #9999](https://github.com/carla-simulator/carla/pull/9999): pending Episode
  exceptions raced their flag/message readers, and map invalidation raced
  publication/consumption. A mutex with optional text and an atomic exchange
  preserve latest/empty messages and new-episode ordering.

Actual source-header tests passed on native MSVC and GCC. The combined future
and atomic suites passed **190 repetitions under ThreadSanitizer** and **190
under AddressSanitizer/UndefinedBehaviorSanitizer**, with no reports. These
counts mean 19 tests repeated ten times per sanitizer configuration. The
no-exception build passed 36 tests (12 repeated three times). A repeatable
`WorldSnapshot` publication benchmark is included in PR #9996: with 256
inactive waiters, publication measured **8.50-9.10 microseconds before** and
**23-30 nanoseconds after**; the zero-waiter case changed from 22-23 to 26-28 ns.
These are native primitive measurements, not end-to-end simulator FPS results.

The actual production streaming subset passes **11 cases repeated 20 times**,
or **220 case executions per configuration**, on native Windows/MSVC Debug,
Linux/GCC Release, ThreadSanitizer and AddressSanitizer/UndefinedBehaviorSanitizer.
Four original-code filters independently reproduce races. The hot listener
getter uses one atomic load, with no new mutex. Its interleaved Release
benchmark measured roughly 0.84–1.07 ns before and 0.86 ns after; differences
this small are noise-sensitive and do not establish a sensor FPS improvement.

The Episode tests build the **full production client and dependencies** and
drive genuine RPC/TCP world-state packets through its deserializer. Seven
cases repeated 20 times pass under each sanitizer configuration: **140 TSAN
executions and 140 ASan/UBSan executions**, with no reports. Original-source
traces reproduce the flag, string and map invalidation races. Independent
review checked message semantics, callback lifetime and publication ordering.

Saved [source review evidence](evidence/source-review/README.md) includes repeat
logs, original failures, build provenance and the listener benchmark. No Unreal
Engine or UE5.8 simulator runtime pass is claimed for these source patches.

## Complete UE5.8 client build and source suites

The complete production `carla-client` library and native Python extension
were built on Windows without the Unreal engine/project or simulator content.
The combined, published source is
[`ee5859b4e63a4b79c69b02e381c95fb5727e0874`](https://github.com/M-Colley/carla/tree/ee5859b4e63a4b79c69b02e381c95fb5727e0874),
based on `defabe35`, with the source/test fixes from PRs #9991–#9999.
All **35 changed source/build/test files** match their individual PR revisions;
see [the exact source map](evidence/source-review/patch-source-map.json).

The rebuilt integrated client passed **306 native tests in 57 suites**, with
no failures/errors/skips, in 62.304 seconds. The actual installed native Python
module passed **92 source Python API tests**, with no failures/errors/skips,
in 76.338 seconds. The latter includes all three native wheel packaging
fixtures under the activated compiler environment. See the
[native JUnit](evidence/source-review/client-tests-integrated.xml) and
[Python API JUnit](evidence/source-review/python-api-tests-integrated.xml).
The original broad run's failures and the focused fixes are retained alongside
the successful integrated reports.

Build inputs were MSVC 19.51 x64, CPython 3.12.10, CMake 4.4.2, Boost 1.90 and
NumPy 2.5.4 headers. The generated
`carla-0.10.0-cp312-cp312-win_amd64.whl` is **1,692,729 bytes**, SHA-256
`8aedb4423378ee0c12b7319de94e8566a5dca3ab7fc18fc84c2bfa1fd760322a`.
The client archive was rebuilt after copying source changes, and the complete
Python module was rebuilt/relinked against it. A preliminary wheel that used
older object files was explicitly excluded from final integrated validation.

With this actual wheel installed, the bridge passes **240 tests with three
explicit live-server skips** under both NumPy **1.26.4** and **2.5.4**. These
final runs use the clean MyoSuite clone at `c0af9c6`; the reports assert its
import path and the standalone bridge's `src` path. Real MuJoCo muscle/contact
outputs for throttle, brake and steering convert successfully into the
compiled `carla.VehicleControl` and `carla.command.ApplyVehicleControl` classes,
including signed 32-bit gear boundaries. No Unreal connection was made.
The [build manifest](evidence/source-review/build-manifest.json) records exact
commands, object/wheel hashes, dependency revisions, environment provenance,
all test counts and both native-binding smoke reports. Exploratory runs using
an older local MyoSuite worktree were superseded by these clean-clone runs.
The source distribution now includes the serialization benchmark and complete
evidence records (including their README/logs); a final wheel/sdist rebuild
and archive-content check passed.

The [fresh-PC guide](NEW_PC_SETUP.md#10-optional-reproduce-the-ue58-client-source-checks-without-the-engine)
now pins this source snapshot and the actual rpclib, GoogleTest and OpenDRIVE
fixture revisions for a separate client-only reproduction. These results
validate native client code and Python bindings. **No Unreal Engine 5.8
simulator build or live physics run is established by them.**

## Fresh-PC rehearsal and independent code audit

The [new-PC guide](NEW_PC_SETUP.md) was rehearsed in a **new standard Python
3.12 virtual environment**, using normal `python -m pip` and a freshly cloned,
separate MyoSuite repository at `c0af9c6`. This was dependency isolation on the
existing Windows PC, not a separate physical PC or a clean Windows installation.
No previous MyoSuite worktree supplied the fresh environment's imports.

[constraints/windows-py312-live.txt](constraints/windows-py312-live.txt) records
the 91 installed dependency/tool versions, excluding the two editable projects,
the separately installed CARLA wheel and pip. The base environment uses NumPy
1.26.4, MuJoCo 3.17.0 and Gymnasium 1.2.3. The fresh install resolved Ruff
0.17.2 and mypy 2.4.0, and both pass. `pip check` reports no broken requirements.

Independent reviews found and fixed:

- `CarlaSession` configured its RPC timeout after its first `get_world` call;
  the configured timeout now covers that initial RPC.
- Valid NumPy calibration endpoints could retain NumPy integer arithmetic and
  overflow for large spans; stored endpoints and shaping parameters are now
  validated Python floats.
- Host MJCF default joint positions, geom/site poses and alternative orientations
  could shift cockpit pivots/surfaces/sensors or prevent composition. Generated
  mechanisms now explicitly set their local placements and orientation mode,
  without modifying the host's elements.
- Vehicle destruction failures in acceptance cleanup could mask the original
  trial exception and omit settings evidence. Both errors and cleanup outcomes
  are retained, and successful measurements cannot pass failed cleanup.

The fresh live run additionally exposed a setup assumption: a newly spawned
car can still be bouncing after 0.5 s. Setup now waits an initial 25 frames,
then requires 10 consecutive frames below 0.05 m/s, bounded to 250 frames / 5 s.
The throttle fixture's previous excitation produced a marginal acceleration
signal for a fully settled car. Excitation is now 0.015 for throttle, 0.01 for
brake and 0.05 for steering. Real MuJoCo checks on 3.6/3.17 establish sustained
throttle contact at that stimulus; excessive excitation that lets the finger
bypass the pedal is excluded. Vehicle acceptance thresholds were unchanged.

Regressions cover NumPy span overflow, host defaults, timeout ordering, cleanup
error preservation, successful measurements with failed cleanup, interrupted
rest and a bounded settling failure. The composition/calibration cases fail
against their previous implementations.

The final fresh-environment CLI [report](evidence/fresh-pc-cli.json) passes all
three scenarios. Its measured outcomes:

| Control | Actual vehicle result | Setup settling frames |
| --- | --- | --- |
| Throttle | 0 → 2.249 m/s; moved 2.473 m in 3 s | 35 |
| Brake | 2.964 → 0.0002 m/s in 2 s | 75 |
| Steering | −25.77° yaw; moved 6.727 m in 2 s | 75 |

The independent full [pytest live report](evidence/fresh-pc-live.json) also
passes all three controls. All 170 tests passed in 25.52 s; statement coverage
was 928/960 = 97%. No tests were skipped. The final
[server probe](evidence/fresh-pc-final-probe.json) shows zero remaining vehicles
and restored asynchronous settings. The specific server process started for
this rehearsal was stopped. Installation, checks, demo and CMake Python-finder
outputs are saved alongside the reports. The finder check confirms the chosen
Python interpreter/development components; it is not a UE5.8 engine build.

This rehearsal validates the published **UE5.5** binary and the guide's Python
setup. The UE5.8 source-build procedure was reviewed against upstream source,
including the engine's DLSS-disabled mode; it remains unexecuted locally.

## Second physical PC reproduction

On 2026-10-23 the [new-PC guide](NEW_PC_SETUP.md) was followed on a separate
Windows 11 Pro machine (build 26300, Intel i7-14700K, 63.7 GB RAM, RTX 5080).
The bridge was cloned fresh at `12bead9`, MyoSuite freshly cloned at `c0af9c6`,
and a new virtual environment was created from uv-managed **CPython 3.12.13**
with the guide's constraints. `pip check` reported no broken requirements.

That machine already had the official CARLA 0.10.0 Windows package. Its
`VERSION` file names CARLA `ada75f92`, content `a32a1930` and engine `6cf20383`;
its `CHANGELOG` identifies the UE5.5 migration. Its cp312 wheel has the same
SHA-256 as the previously tested release wheel (`69047c3f...b99579`).
The server was started with `-nullrhi -nosound -unattended -notrace
-carla-rpc-port=2000`. Probe: client/server `0.10.0`, `Town10HD_Opt`, 155 spawn
points, 11 vehicle blueprints and asynchronous mode.

| Check | Result |
| --- | --- |
| Offline suite, ruff, mypy, wheel/sdist | 240 passed, 3 live skips; all checks pass |
| Acceptance CLI | Passed all three scenarios |
| Live-enabled suite | **243 passed, 0 skipped, 97% coverage**, 14.89 s |
| Final probe | No remaining vehicles; asynchronous settings restored |

The CLI's measured outcomes were:

| Control | Actual vehicle result | Peak contact | Peak muscle force |
| --- | --- | --- | --- |
| Throttle | 0 → 2.249 m/s; moved 2.473 m in 3 s | 21.76 N | 255.55 N |
| Brake | 2.964 → 0.0002 m/s in 2 s | 13.82 N | 251.49 N |
| Steering | −25.77° yaw; moved 6.727 m in 2 s | 75.59 N | 288.08 N |

The vehicle outcomes match the first PC's fresh-environment run to the
reported precision.
Evidence: [environment record](evidence/second-pc-0.10.0-environment.txt),
[CLI report](evidence/second-pc-0.10.0-cli.json),
[live pytest report](evidence/second-pc-0.10.0-pytest.json),
[JUnit](evidence/second-pc-0.10.0-suite.xml),
[suite summary](evidence/second-pc-0.10.0-suite.txt) and
[installed packages](evidence/second-pc-0.10.0-pip-freeze.txt). The server
processes started for this run were stopped afterwards.

This is a second-machine reproduction of the **UE5.5** result. It does not
establish UE5.8 runtime compatibility. The UE5.8 build attempt on the same
machine is recorded in [RUNTIME_STATUS.md](RUNTIME_STATUS.md#second-pc-ue58-build-attempt).

## Extended UE5.5 validation on the second PC

On 2026-10-24 the same package, bridge commit and environment were exercised
further. All runs used one exclusive ticking client and `Town10HD_Opt`.

**Fresh `-nullrhi` run.** The acceptance CLI passed, and the live-enabled suite
again passed **243 tests with zero skips** (97% coverage, 11.10 s). In its
[session report](evidence/ue55-nullrhi-session.json), 1,200 consecutive muscle
frames ran at 452 frames per wall second, with maximum clock drift 0.536 µs and
maximum applied-control error 2.95e-8. A competing client's tick was detected,
the session invalidated and full braking observed. See the
[JUnit](evidence/ue55-nullrhi-suite.xml) and [summary](evidence/ue55-nullrhi-suite.txt).

**Repeatability.** Five consecutive CLI runs all passed; outcomes are in
[ue55-repeatability.json](evidence/ue55-repeatability.json). MuJoCo contact and
muscle peaks were bit-identical across runs. Across runs, brake and steering
end speeds varied by less than 4e-6 m/s, displacements by less than 6e-6 m and
steering yaw by 8.4e-5°. Throttle end speed ranged
2.239–2.258 m/s (SD 0.0096 m/s), because each throttle trial starts from a
slightly different residual speed after settling (0.0027–0.0054 m/s).

**All four-wheel vehicles.** [ue55-vehicle-matrix.py](evidence/ue55-vehicle-matrix.py)
runs each muscle-operated trial separately for every four-wheel blueprint on
the server, so one failure cannot hide later results. **All 33 trials passed**
with the unchanged thresholds, vehicles destroyed and settings restored
([results](evidence/ue55-vehicle-matrix.json)):

| Vehicle | Mass | Throttle gain / distance | Brake | Steering yaw / speed |
| --- | --- | --- | --- | --- |
| Ford ambulance | 3,000 kg | +1.98 m/s / 2.18 m | 2.50 → 0.0001 m/s | −18.7° / 3.21 m/s |
| CarlaCola truck | 3,000 kg | +2.72 m/s / 3.02 m | 3.42 → 0.0000 m/s | −18.7° / 3.90 m/s |
| Dodge Charger | 1,920 kg | +2.96 m/s / 3.21 m | 3.89 → 0.0005 m/s | −33.6° / 4.69 m/s |
| Dodge Charger police | 1,920 kg | +2.60 m/s / 2.85 m | 3.34 → 0.0000 m/s | −28.8° / 3.99 m/s |
| Fire truck | 3,000 kg | +1.90 m/s / 2.15 m | 2.41 → 0.549 m/s | −12.3° / 2.70 m/s |
| Mitsubishi Fuso | 3,000 kg | +3.29 m/s / 3.71 m | 4.16 → 2.278 m/s | −20.2° / 4.70 m/s |
| Lincoln MKZ | 1,696 kg | +4.70 m/s / 5.04 m | 6.53 → 1.751 m/s | −55.6° / 8.10 m/s |
| Mini Cooper | 1,130 kg | +4.21 m/s / 4.62 m | 5.66 → 0.602 m/s | −47.9° / 6.75 m/s |
| Nissan Patrol | 2,355 kg | +2.25 m/s / 2.47 m | 2.96 → 0.0002 m/s | −25.8° / 3.93 m/s |
| Mercedes Sprinter | 3,000 kg | +1.88 m/s / 2.08 m | 2.35 → 0.0000 m/s | −17.2° / 2.73 m/s |
| Ford taxi | 1,920 kg | +3.02 m/s / 3.28 m | 4.10 → 0.0011 m/s | −37.7° / 5.17 m/s |

The identical muscle stimulus therefore produces vehicle-specific responses
from CARLA's own dynamics. The brake trial's fixed 2 s window does not stop
the faster or heavier vehicles completely, but every one meets the required
deceleration.

**Five-minute soak.** [ue55-soak.py](evidence/ue55-soak.py) ran **15,000
frames (300 simulated seconds)** in 29.1 s wall time
([report](evidence/ue55-soak.json)). Each 6 s cycle has a 2 s muscle press of
the throttle followed by a 4 s release with a scalar 0.5 brake. Every frame
advanced exactly one CARLA frame by 0.02 s. Maximum applied-control error was
2.95e-8. All 50 presses accelerated the car: +1.25 m/s for the first press
from the initial posture, then +1.62 to +2.02 m/s.
Server and client private memory stayed at 3.9 GB and 0.81 GB throughout.
Vehicle, settings and actor IDs were restored.

The soak found two things the 1,200-frame test could not:

- CARLA's elapsed time falls behind MuJoCo's by exactly
  `n × (0.02 − float32(0.02)) = n × 4.470e-10 s`. The first soak attempt
  stopped at frame 4,474 when this crossed the 2 µs absolute bound copied from
  the 1,200-frame test. The 1,200-frame test's 0.536 µs matches the same
  expression to 1e-11 s, consistent with CARLA advancing by the single-precision
  step. The soak therefore bounds the residual after this term; it stayed
  ≤ 3.6e-9 s, with final drift −6.70 µs. The bridge's per-step tolerance is
  unaffected. The README now recommends aligning long recordings by frame.
- With flexor excitation alone, the passive finger stays curled after release
  and drifts sideways. In an offline MuJoCo-only reproduction, it pressed the
  pedal in three bursts and missed it from the fourth on. Co-activating both
  abductors at 0.05, plus extensor 0.02 during release, gives an identical press
  every burst (mean throttle 0.5665, 22.65 N contact) and full release.
  This is a property of the scripted acceptance fixture, not of the bridge.

**Rendered server.** The package was restarted without `-nullrhi`, using
`-RenderOffScreen` at default quality on the RTX 5080. It used about 6 GB of
VRAM and 11.4 GB of RAM. The CLI passed, and the full live-enabled suite passed
**243 tests with zero skips** in 27.09 s ([JUnit](evidence/ue55-rendered-suite.xml),
[CLI report](evidence/ue55-rendered-cli.json),
[session report](evidence/ue55-rendered-session.json)). Compared with the
`-nullrhi` CLI run, end speeds agreed within 3.2e-5 m/s, displacements within
8e-6 m and yaw within 7.3e-4°. The 1,200-frame lockstep test ran at
110 frames per wall second, with the same 0.536 µs drift.

**Rendered video.** [ue55-muscle-drive-video.py](evidence/ue55-muscle-drive-video.py)
recorded one continuous drive with a camera attached to the vehicle. The
muscle throttle accelerated the Nissan Patrol from rest to 4.99 m/s in 4 s.
Muscle steering then turned it 42° left in 2 s, with a scalar 0.3 cruise
throttle. Finally, the muscle brake stopped it from 6.47 m/s in 2.54 s. Each 1920×720 frame
pairs the CARLA camera image from the same synchronous tick (all 475 matched)
with an off-screen MuJoCo render of the finger and mechanism. The MP4 (11.5 s,
50 fps, 28 MB) is kept outside Git under `artifacts/ue55/`. The
[per-frame log](evidence/ue55-muscle-drive-video.json) records the shown
controls, forces and camera frame numbers. The started servers were stopped
afterwards.

## One MyoSuite full body operates every control

The single-finger fixtures above test one mechanism per model. On 2026-10-24
they were superseded for whole-vehicle control by a single seated driver:
MyoSuite's `myofullbody` from `myo_sim` 0.2.3, **416 muscles**, composed with
the cockpit by `ModelBuilder` (`myosuite_carla.fullbody`). One model and one
motor program operate everything in one continuous CARLA drive:

| Body part and muscles | Mechanism | Control |
| --- | --- | --- |
| Right soleus/gastrocnemii; tibialis anterior to release | Throttle pedal | `throttle` |
| Left soleus/gastrocnemii; tibialis anterior to release | Brake pedal | `brake` |
| Both elbows' flexors/extensors, PID stretch reflex | Two free-spinning cradles, 3 and 9 o'clock | `steer` |
| Right FDS2/FDP2; EIP/EDC2 to release | Sequential paddle | `gear`, `manual_gear_shift` |
| Right FDS5/FDP5; EDM/EDC5 to release | Reverse button, held | `reverse` |
| Left FDS2/FDP2; EIP/EDC2 to release | Parking-brake button, held | `hand_brake` |

**Model.** The root joint is removed so the pelvis sits on the seat, and
gravity is off as in the fixtures. Trunk, hips (1.35 rad flexion, 0.1 rad
abduction), knees (1.25 rad), subtalar joints, shoulders, forearm rotation and
wrists are held by joint-equality locks. The arm posture was solved by forward
kinematics with the model's own joint couplings, placing both hands at chest
height with forearms forward and thumbs up. Ankles, toes, elbows and all digits
stay free. The body settles for 3 s with released-limb antagonist tone. Pedals
and cradle plates are then placed along their travel directions until they are
1.37–1.5 mm from the limb, measured with `mj_geomDistance`. Each finger button
is placed on that digit's own simulated pad path, 6–7 mm ahead of the rest pose.
Buttons contact only their digit through explicit MuJoCo contact pairs. The
cradle plates bear only on the metacarpals. `driver.advance` rejects external
forces.

**Offline checks** ([tests/test_fullbody.py](tests/test_fullbody.py)):

- each foot presses only its pedal and releases;
- push-pull reaches steer ±0.36–0.40 at a ±0.14 rad offset, with no pedal or
  button cross-talk;
- finger buttons hold steadily and release;
- four paddle pulls give gears 1, 2, 3, then automatic;
- the shifter counts each edge once;
- importing the package loads neither CARLA nor MyoSuite;
- the real `CarlaBridge` delivers the measured controls to the CARLA test
  double.

**Live drive.** [`examples/validate_fullbody.py`](examples/validate_fullbody.py)
and the opt-in [live test](tests/test_live_fullbody.py) run 23 scripted phases,
about 22 s of simulated driving. Every frame verifies one-frame lockstep and
CARLA's applied throttle, brake, steer, handbrake and manual-shift flag.
Reverse and manual gears must be reported within 25 frames; CARLA needed 2.
All five recorded runs passed every check. Three ran on a rendered server
(two CLI runs and the video run), and two on `-nullrhi` (the live pytest and a
following CLI run). The values below were identical to the reported precision
in four of them. The last `-nullrhi` CLI run differed slightly (1.48 m, −6.9°,
2.33 m/s):

| Check | Measured |
| --- | --- |
| Foot throttle accelerates | 0 → 1.07 m/s over 1.50 m in 3 s |
| Parking brake resists foot throttle | 0.01 m in 2 s at throttle 0.48, vs 1.50 m released |
| Push-pull steers left under foot throttle | −7.0° yaw, steer −0.43 |
| Push-pull steers right under foot throttle | +6.0° yaw, steer 0.55 |
| Foot brake stops the car | 2.34 → 0.012 m/s |
| Finger-held reverse drives backwards | −1.16 m along the heading |
| Reverse released | flag cleared |
| Paddle selects manual gears 1, 2, 3 | CARLA reported gears 1, 2, 3 |
| Paddle returns to automatic | manual shift cleared |
| Parking brake stops the rolling car | 1.56 → 0.01 m/s, brake pedal unused |

Measured contact forces were 12–15 N at the throttle foot and 88–102 N at the
brake foot. The hands bore 38–61 N on the cradles while steering, and the
fingers 1–4 N on the buttons. Driving-muscle forces peaked at 104–884 N. Net
heading after the left/right manoeuvre was −0.5°. Every vehicle was destroyed,
and world settings and actor IDs were restored.
Evidence: [phase summaries, checks and every tenth frame of all five runs](evidence/ue55-fullbody-drive.json),
[final suite JUnit](evidence/ue55-final-suite.xml) and [summary](evidence/ue55-final-suite.txt).
[ue55-fullbody-video.py](evidence/ue55-fullbody-video.py) recorded the
rendered run with a vehicle-attached camera; all 1,097 drive frames matched
their CARLA ticks. The 24.5 s MP4 is kept outside Git.

Defects found and fixed while building the driver:

- **Cockpit touch sensors under-read firm contacts.** Touch sites were 0.1 mm
  larger than their geoms. MuJoCo places a contact point midway through the
  penetration, so a foot pressing 0.4–0.7 mm into a pedal registered 0 N. The
  margin is now 2 mm; a touch sensor still counts only its own body's contacts.
  Pedal contact force now equals spring stiffness × travel. Contact values in
  earlier sections were measured with the old margin and may under-report.
- **Two hands on fixed cradles squeezed the wheel.** Turning the wheel tilted
  the plates and wedged the right hand (≈185 N steady force on a right turn).
  The cradles now spin freely on their posts, like spinner knobs: 3.9–13.6 N.
- **Single-tendon thumb presses buckle.** Under sustained FPL load the thumb's
  CMC joint snapped to its limits within 0.5–3 s, with or without opponens,
  abductor or extensor co-activation. Index and little fingers held every frame
  of a 5 s test;
  reverse therefore uses the little finger.
- **Fingertips sweep past small buttons.** Buttons placed on the initial
  tangent were missed as the finger curled. Placing them on the simulated pad
  path, with a stiffer end stop and a realistic button mass, made presses
  reliable.
- **Strict same-frame reverse/gear checks fail on real CARLA**, because
  `get_control()` reports the gearbox, which lags by two frames.

Limitations: this is a scripted motor program, not a learned or human-fitted
policy. Proximal joints are locked, gravity and vehicle inertial loads do not
act on the body, and braking uses the left foot. Buttons are a palm-strapped
remote, and reverse is hold-to-reverse. Muscle excitations were chosen to
produce moderate controls (throttle 0.38–0.48).

## Package verification

Offline checks ran against MuJoCo 3.6.0 and 3.16.0; the final live-enabled suite
used 3.17.0. They cover:

- Actual MyoSuite finger muscle excitation physically operating throttle, brake
  and steering; idle and disconnected-contact comparisons establish causality.
- Spring return, collision forces, joint-address and sensor-component resolution,
  custom calibration, endpoint saturation and simultaneous-pedal behavior.
- Cockpit composition with real elbow/arm/leg models, preserving all muscle
  actuators; explicit host inertias, all compiler inertia-inference settings,
  degree/radian compiler settings, placements and independent namespaces.
- Actual MuJoCo stepping with strict CARLA API doubles: control-before-tick
  ordering, frame alignment, version mismatch, frame gaps, timing errors, RPC
  failures, missing actors, invalid inputs, hook errors and retryable cleanup.
- Gymnasium action/observation/reward/termination preservation and reset handling.
- Offline example execution through the installed API, independent of the
  repository working directory. Importing the package loads neither CARLA nor
  MyoSuite.

The deterministic offline probe example produces throttle approximately `0.691`
and steering approximately `0.176`, then returns all controls to zero. Its probe
is scripted; separate causal tests exercise actual muscle actuation.

Historical result before the live-runner additions: **133 passed, 1 skipped**
on each MuJoCo version. The skipped test is the
explicitly gated live-server test. Source statement coverage on MuJoCo 3.16.0
is **97%**. Package type checking and Ruff pass, all changed-file pre-commit
hooks pass, and the wheel and source distribution build successfully.

Commands from the repository root:

```shell
python -m pytest tests -q
python -m pytest tests --cov=myosuite_carla --cov-report=term-missing -q
python -m build
python -m mypy src/myosuite_carla --ignore-missing-imports --follow-imports=skip
python -m ruff check src tests examples
python -m ruff format --check src tests examples
```

The standalone GitHub Actions workflow defines offline jobs for Linux Python
3.10/3.14 and Windows Python 3.13. It installs MyoSuite `dev` separately. The live
job is manually gated and requires a prepared self-hosted CARLA UE5.8 runner.
Those remote jobs were not executed locally.

## Historical MyoSuite dependency regression checks

The required model-builder, CPU terms, fragment-compatibility, parity and registry
modules produced **312 passed, 2 skipped, 4 expected failures and 4 failures**
under MuJoCo 3.16.0. All four failures were reproduced independently in a pristine
checkout of the `dev` base (`c0af9c6`), with the same interpreter/dependencies:

- `test_parity[myoChallengeBaodingP2-v1]`
- `test_parity[myoChallengeRelocateP1-v0]`
- `test_parity[myoHandReorient8-v0]`
- `test_parity[myoLegRoughTerrainWalk-v0]`

These are existing parity-baseline mismatches in the external MyoSuite
dependency. No environment implementation, registered contract or parity
baseline is changed by this standalone package.

`pre-commit run --all-files` passed the other hooks but identified pre-existing
indentation formatting in `myosuite/utils/examine_sim.py`; that unrelated
automatic edit was reverted. The changed-file hooks are checked separately.

## Initial live simulator results before the fresh-PC audit

The official release was downloaded using the `ue58-dev` repository's included
download procedure, then started with:

```powershell
$runtime = 'D:/carla-downloads/Carla-0.10.0-Win64-Shipping/Carla-0.10.0-Win64-Shipping'
Start-Process -FilePath "$runtime/CarlaUnreal.exe" -WorkingDirectory $runtime -ArgumentList '-nullrhi','-nosound','-unattended','-notrace','-carla-rpc-port=2000' -WindowStyle Hidden
```

The package's own `CHANGELOG` identifies UE5.5. Both client and server report
`0.10.0`; the map is `Carla/Maps/Town10HD_Opt`, with 155 spawn points and 11
vehicle blueprints. The selected vehicle was `vehicle.nissan.patrol`. Exact
engine patch and server source commit were not established; the shared version
string does not establish an engine branch. Archive/wheel hashes and paths are
saved in [the download manifest](evidence/carla-download-manifest.json).

Actual command from this repository root:

```powershell
.venv-carla/Scripts/python.exe examples/validate_carla.py --host 127.0.0.1 --port 2000 --timeout 30 --target-ref 0.10.0 --build-ref 0.10.0 --output artifacts/carla-0.10.0-live.json
```

The CLI passed. Its complete [measured telemetry](evidence/carla-0.10.0-live.json)
records every requested/applied control and frame, muscle/contact measurement,
vehicle pose, velocity and cleanup result. Outcomes:

| Muscle-operated control | Actual vehicle result | Peak contact | Peak muscle force |
| --- | --- | --- | --- |
| Throttle, 3 seconds | 0.025 → 0.930 m/s; moved 1.190 m | 13.82 N | 251.49 N |
| Brake, 2 seconds | 2.967 → 0.0002 m/s | 13.82 N | 251.49 N |
| Steering, 2 seconds | Yaw changed −25.79°; moved 6.733 m | 75.59 N | 288.08 N |

Setup commands settled the vehicle and accelerated the brake/steering trials;
the steering trial used scalar cruising throttle `0.3`. The measured control in
each trial came from actual MyoSuite muscle/contact motion. No external MuJoCo
forces were applied. These fitted finger fixtures establish physical coupling;
they are not a trained human driver or a combined hands-and-feet policy.

The entire suite then passed independently with the live test enabled:

```powershell
$env:CARLA_BRIDGE_LIVE = '1'
$env:CARLA_HOST = '127.0.0.1'
$env:CARLA_PORT = '2000'
$env:CARLA_TIMEOUT = '30'
$env:CARLA_TARGET_REF = '0.10.0'
$env:CARLA_BUILD_REF = '0.10.0'
$env:CARLA_LIVE_OUTPUT = 'artifacts/carla-0.10.0-pytest.json'
.venv-carla/Scripts/python.exe -m pytest tests --cov=myosuite_carla --cov-report=term-missing --junitxml=test-results/carla-live-suite.xml -q
```

That second [live report](evidence/carla-0.10.0-pytest.json) also passes all three
scenarios. Commands matched CARLA's applied controls within `1e-5`; each step
advanced exactly one frame by 0.02 seconds. Every trial destroyed its vehicle
and restored all captured world settings. A final
[RPC probe](evidence/carla-runtime-probe.json) confirmed no vehicles remained
and asynchronous/default settings were restored. The server process started
for validation was then stopped; its downloaded installation is retained.

### Defect found only by actual runtime testing

Initial live runs failed intermittently because `vehicle.apply_control()` sends
asynchronously: the next tick sometimes executed with the previous input. The
[retained failing report](evidence/carla-async-delivery-failed.json) includes
requested/applied values and cleanup evidence. The fix submits
`client.apply_batch_sync([ApplyVehicleControl(...)], False)`, checks the response,
then performs the existing single `world.tick`. The false flag prevents an
extra tick. Both passing live runs use this fix, with no relaxed assertions.
Regression tests cover acknowledgement-before-tick, rejected/malformed batches,
transport failures and retryable braking/cleanup.

## UE5.8 runtime boundary

The requested `ue58-dev` source was downloaded to `D:/carla-ue58-dev`, pinned to
`defabe35d1ad47c4231d4f7fb1f4e46ac2e08ec5`. No runnable UE5.8 server or matching
wheel was obtainable from the inspected official release/artifact sources.
The earlier attempt recorded in [evidence/live-attempt.json](evidence/live-attempt.json) has
`status: failed`, error `ModuleNotFoundError: No module named 'carla'`, and no
executed scenarios. This is evidence of the unavailable dependency, not a live
CARLA pass. [RUNTIME_STATUS.md](RUNTIME_STATUS.md) records the installation,
release, artifact and machine investigation. A normal UE5.8 source build needs
more disk than this machine has available. The UE5.5 results above do not close
that target-specific validation gap.

The acceptance CLI and opt-in pytest now use real MyoSuite muscle excitation,
mechanism contact and measured travel to test actual vehicle acceleration,
braking and turning. Each control has its own fitted MyoSuite finger fixture;
setup phases use scalar commands to settle/accelerate the vehicle, and the
steering trial uses scalar cruising throttle. The acceptance mechanism is moved
by its muscles and contacts, without externally applied forces. The runner
checks applied commands, frame timing, actor destruction and restoration of
world settings, and preserves JSON telemetry when a scenario fails.

Run from the standalone root once a matching client/server pair is available:

```shell
python examples/validate_carla.py --host 127.0.0.1 --port 2000 --build-ref ue58-dev --build-commit ACTUAL_COMMIT_SHA --output artifacts/carla-live.json
```

The CLI exits nonzero and writes a failed report if CARLA is missing or a check
fails. Build ref/commit are caller declarations; RPC cannot attest source
provenance. Record the actual server build metadata with any future passing
report. `CARLA_BRIDGE_LIVE=1 python -m pytest tests/test_live_server.py -v` runs
the same checks, using `CARLA_HOST`, `CARLA_PORT`, `CARLA_BUILD_REF`,
`CARLA_BUILD_COMMIT`, `CARLA_TARGET_REF` and `CARLA_LIVE_OUTPUT` for configuration. Without explicit
enablement the live test is skipped. Offline success does not establish
live-server validation.

The package supplies coupling, physical mechanisms and test fixtures. It does
not supply a trained driving policy, fitted human driver, registered driving
task, batched GPU CARLA simulation or automatic biomechanical force feedback.
