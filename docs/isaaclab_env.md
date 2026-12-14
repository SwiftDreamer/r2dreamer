# Isaac Lab 3

We run the training loop inside [`launch_simulation`](../envs/isaaclab.py).
Isaac Lab uses the task configuration to decide whether it needs to start
Omniverse Kit. We pass the same configuration to `gym.make` and close the
environment before the simulator shuts down.

## Why defer the reset?

Suppose the drone flies into a wall. Isaac Lab normally resets the drone
on the same step and returns the camera image at the new starting position.
If we store that image in replay alongside the collision penalty, we train
the world model to predict that flying into a wall takes you back to the start.

We want both observations in replay. On the step that ends the episode we
keep the last observation and the reward. On the next call to `step`, the
trainer passes in `done=True` for that drone. We zero its action, reset it
and return the initial observation with zero reward. The other drones keep
flying.

| Observation | `is_first` | `is_last` | `is_terminal` |
|---|---|---|---|
| During an episode | 0 | 0 | 0 |
| Collision that ends the episode | 0 | 1 | 1 |
| Time limit reached | 0 | 1 | 0 |
| Start of the next episode | 1 | 0 | 0 |

For direct tasks we override `_reset_envs_from_buffer` to reset the environments
that finished on the previous step. Manager-based tasks call `_reset_idx`
directly. We defer that reset until just before `compute(update_history=True)`.
Computing the observations a second time after the reset would append an extra
frame to the history of every drone that kept flying.

## Camera observations

The [drone config](../configs/env/isaaclab_drone.yaml) expects a depth image
in meters `[B, 48, 80, 1]` and a state vector `[B, 15]`. We clip depth to
`[0.6, 6.0]` m and map it linearly to `[0, 255]` for storage in replay.
NaN and positive infinity map to 255, negative infinity to 0.
[Dreamer](../dreamer.py) divides the image by 255 before encoding it.

For tasks like Cartpole, we read the current frame directly from
`tiled_camera` and replace `policy` with `image`. We take the first available
output in the order RGB, RGBA, depth, distance to camera, distance to image
plane. We drop the alpha channel for RGBA and scale distances by the camera's
far clipping plane. This path already produces byte images, so we leave
`depth_range` unset.

If the image size differs from the configured size, we resize it on the GPU
using bilinear interpolation.
