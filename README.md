# Go2 Tactile Locomotion Experiments

Jasmeh Singh's simulation extensions to
[Charlescai123/isaac-wild-go2](https://github.com/Charlescai123/isaac-wild-go2):
tactile/contact-feedback processing, adaptive gait parameters, terrain-aware
rewards and iterative fixes for headless training and camera/planner failures.

![Project-specific extension workflow](docs/images/tactile-workflow.svg)

**This is an extension of an existing framework.** The original quadruped stack,
robot assets, runtime learning framework, teacher/student architecture and base
controllers come from upstream and bundled dependencies. This project does not
claim to have created Isaac Gym, the Go2 robot or the upstream learning framework.

## My changes

| Contribution | Source |
|---|---|
| Contact forces and heuristic friction/roughness/slope feedback, warnings and gait adjustments | [`tactile_sensor.py`](src/envs/robots/modules/sensor/tactile_sensor.py) |
| Smoothed stride, swing-height and contact-time adaptation | [`adaptive_gait_generator.py`](src/envs/robots/modules/gait_generator/adaptive_gait_generator.py) |
| Tactile-aware reward components and terrain configuration | [`go2_tactile_rewards.py`](src/envs/go2_tactile_rewards.py), [`tactile_config.py`](src/configs/tactile_config.py) |
| Environment/controller integration and observation revisions | [`go2_wild_env.py`](src/envs/go2_wild_env.py), [`coordinator.py`](src/coordinator/coordinator.py) |
| Camera singular-matrix handling, map fallbacks and headless execution fixes | Camera, planner and environment history |
| Training instrumentation and tensor/logging/import fixes | [`TRAINING_README.md`](TRAINING_README.md), training and motor-module commits |

See [CONTRIBUTIONS](docs/CONTRIBUTIONS.md) for commit evidence and precise limits,
[SETUP](docs/SETUP.md) for prerequisites, and [HISTORY](docs/HISTORY.md) for the
consolidated trial branches.

## Status and limits

This is an experimental Isaac Gym codebase. Terrain estimates are heuristics from
simulation contact/state data, not a calibrated physical tactile sensor or a
validated material classifier. The repository does not establish improved
locomotion, robust safety, successful full-budget training or real-robot deployment.
No GPU training was rerun during the December 2026 documentation cleanup.

The selected main code comes from the August 2025 implementation branch, which
contains the actual tactile modules. The December 2025 documentation-pass branch
omitted those modules while retaining imports and optimistic readiness claims;
it is preserved as history, not used as the implementation baseline.

Images and videos retained from upstream under `docs/` illustrate the original
framework. They are not evidence of results produced by my extensions.
Existing third-party license notices remain in bundled dependencies; no new
license is asserted for upstream code or assets.
