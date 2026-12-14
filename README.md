# DreamerV3 for drone navigation

We're adapting the PyTorch implementation of DreamerV3 from [R2-Dreamer][r2dreamer]
for point-goal navigation. The drone gets the position of the goal relative to
itself at each step. We'd like it to learn to get there without flying into
anything, even in an environment it hasn't seen before.

## Isaac Lab 3

Use the [SURF runtime](https://github.com/SwiftDreamer/surf-prototyping) for
Isaac Lab training. Set `SURF_PROJECT` in the runtime's `.env` to the absolute
path of this checkout. The container mounts it at `/work` and supplies Python
3.12, PyTorch and Isaac Lab.

Our first [point-to-point task](envs/tasks/point_to_point.py) has two boxes
between the drone and a fixed goal. We give it a depth image, IMU readings
and the goal relative to the drone. The relative goal comes from the
simulator pose. On a real drone we'd have to estimate it.

From `surf-prototyping/`, check the sensors and fly a scripted detour, then
start training.

```bash
./sim python /work/runs/check_point_to_point.py
./sim python /work/train.py --config-name=point_to_point
```

For a short training check, append `env.steps=420`. The [training config](configs/point_to_point.yaml)
uses one environment and the 12M model. See [the task description](docs/isaaclab_env.md)
for the controls, reward and observations. To run Cartpole with a camera,
use `--config-name=isaac_cartpole`.

## Other environments

Use Python 3.11 for the standalone benchmark dependencies. See
[Docker setup](docs/docker.md) for the corresponding container.

```bash
# Select dmc, atari, crafter, metaworld, memorymaze or all
pip install -e ".[dmc,metaworld]"
```

The default task is `dmc_walker_walk`. Run TensorBoard in a second terminal
to follow training.

```bash
python3 train.py logdir=./logdir/test
tensorboard --logdir ./logdir
```

See [tensor shapes](docs/tensor_shapes.md) for the notation we use in the code.

## Benchmarks

| Environment        | Observation | Action | Budget | Description |
|-------------------|---|---|---|-----------------------|
| [Meta-World](https://github.com/Farama-Foundation/Metaworld) | Image | Continuous | 1M | Robotic manipulation with complex contact interactions.|
| [DMC Proprio](https://github.com/deepmind/dm_control) | State | Continuous | 500K | DeepMind Control Suite with low-dimensional inputs. |
| [DMC Vision](https://github.com/deepmind/dm_control) | Image | Continuous |1M| DeepMind Control Suite with high-dimensional images inputs. |
| [DMC Subtle](envs/dmc_subtle.py) | Image | Continuous |1M| DeepMind Control Suite with tiny task-relevant objects. |
| [Atari 100k](https://github.com/Farama-Foundation/Arcade-Learning-Environment) | Image | Discrete |400K| 26 Atari games. |
| [Crafter](https://github.com/danijar/crafter) | Image | Discrete |1M| Survival environment to evaluates diverse agent abilities.|
| [Memory Maze](https://github.com/jurgisp/memory-maze) | Image |Discrete |100M| 3D mazes to evaluate RL agents' long-term memory.|
| [Isaac Lab 3](https://github.com/isaac-sim/IsaacLab) | State / Image | Continuous | 0.5M-1M | Cartpole with state observations or camera images. |
| [Point-to-point flight](docs/isaaclab_env.md#point-to-point-flight) | Depth + state | Continuous | 100K | Fly around two boxes to reach a fixed goal. |

Use Hydra to select a benchmark and a specific task using `env` and `env.task`, respectively.

```bash
python3 train.py env=dmc_vision env.task=dmc_walker_walk
```

## Headless rendering

If you run MuJoCo-based environments (DMC / MetaWorld) on headless machines, you may need to set `MUJOCO_GL` for offscreen rendering. **Using EGL is recommended** as it accelerates rendering, leading to faster simulation throughput.

```bash
# For example, when using EGL (GPU)
export MUJOCO_GL=egl
# (optional) Choose which GPU EGL uses
export MUJOCO_EGL_DEVICE_ID=0
```

More details: [Working with MuJoCo-based environments](https://docs.pytorch.org/rl/stable/reference/generated/knowledge_base/MUJOCO_INSTALLATION.html)

## Code formatting

If you want automatic formatting/basic checks before commits, you can enable `pre-commit`:

```bash
pip install pre-commit
# This sets up a pre-commit hook so that checks are run every time you commit
pre-commit install
# Manual pre-commit run on all files
pre-commit run --all-files
```

## Citation

If you find this code useful, please consider citing:

```bibtex
@inproceedings{
morihira2026rdreamer,
title={R2-Dreamer: Redundancy-Reduced World Models without Decoders or Augmentation},
author={Naoki Morihira and Amal Nahar and Kartik Bharadwaj and Yasuhiro Kato and Akinobu Hayashi and Tatsuya Harada},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=Je2QqXrcQq}
}
```

[r2dreamer]: https://openreview.net/forum?id=Je2QqXrcQq
