# Setup and execution

This is the legacy Isaac Gym Preview 4 framework, not Isaac Lab. Use a compatible
Linux/NVIDIA GPU environment and install Isaac Gym separately under NVIDIA's terms.
The original environment files are retained as historical dependency specifications;
they are not a newly verified lock or a guarantee of compatibility with current packages.

```sh
git clone https://github.com/jasmehsoccer/go2-tactile-locomotion.git
cd go2-tactile-locomotion
conda env create -f environment.yml
conda activate isaac-wild
python -m pip install -r requirements.txt
python -m pip install -e extern/rsl_rl
export PYTHONPATH=.:extern/go2_sdk:extern/rsl_rl
```

Install Isaac Gym using its own instructions before running simulation. Native
Unitree SDK bindings, Boost/LCM and the bundled SDK build are required by some
execution paths; they are separate dependencies, not project contributions.
See the archived upstream-derived README for the original build instructions.

The implementation's documented headless training command is:

```sh
python src/scripts/train.py --config=src/configs/wild_env_config.py --num_envs=1 --use_gpu=True --enable_ha_teacher=True --show_gui=False --experiment_name=tactile_experiment
```

`src/scripts/ppo/train.py` provides the separate PPO path. Inspect configuration
and training flags before launching expensive jobs. The detailed examples in
TRAINING_README describe instrumentation, not observed completed training results.

Do not treat this simulation setup as a real-robot deployment procedure.
