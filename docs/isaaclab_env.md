# Isaac Lab 3

We run the training loop inside [`launch_simulation`](../envs/isaaclab.py).
Isaac Lab uses the task configuration to decide whether it needs to start
Omniverse Kit. We pass the same configuration to `gym.make` and close the
environment before the simulator shuts down.

## Point-to-point flight

The [drone](../envs/tasks/point_to_point.py) starts at `(0, 0, 1)` and
has to reach `(6, 0, 1)`. The first box blocks the direct path. The second
is a meter to the left of that path. The layout is fixed, so the policy
could learn a single maneuver that works every time without using depth.

At 20 Hz the policy commands forward, left and vertical velocity and a yaw
rate. The limits are 1.5 m/s on each horizontal axis, 0.5 m/s vertically
and 1.5 rad/s in yaw. We simulate a 1 kg box at 200 Hz and apply forces
directly to track these commands. It can accelerate sideways without tilting.

The reward is the decrease in distance to the goal in meters minus 0.01 per
step. We add 10 for getting within 0.35 m of the goal or subtract 5 for
coming within 0.25 m of a box or leaving the flight area. Either ends the
episode. The time limit is 20 seconds.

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

The [point-to-point config](../configs/env/isaaclab_point_to_point.yaml)
uses depth in meters `[B, 64, 64, 1]` and a state vector `[B, 9]` containing
acceleration, angular velocity and the relative goal, all in the body frame.
We compute the goal vector from the simulator's position and orientation.
The separate [drone config](../configs/env/isaaclab_drone.yaml) specifies
a proposed 48 x 80 camera and 15 state inputs. Its task ID is a placeholder.

We clip depth to the configured range (0-10 m for point-to-point flight)
and map it linearly to `[0, 255]` for storage in replay.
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
