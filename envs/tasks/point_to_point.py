"""Depth-based flight from (0, 0, 1) to (6, 0, 1), around two boxes."""

import torch
from isaaclab import sim
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ImuCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.renderers import IsaacRtxRendererCfg


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim.DomeLightCfg(intensity=2000))
    drone = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/drone",
        spawn=sim.CuboidCfg(
            size=(0.3, 0.3, 0.1),
            rigid_props=sim.RigidBodyPropertiesCfg(),
            collision_props=sim.CollisionPropertiesCfg(),
            mass_props=sim.MassPropertiesCfg(mass=1.0),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.1, 0.3, 0.8)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
    )
    box1 = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/box1",
        spawn=sim.CuboidCfg(size=(0.5, 1.0, 3.0), collision_props=sim.CollisionPropertiesCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.0, 0.0, 1.5)),
    )
    box2 = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/box2",
        spawn=sim.CuboidCfg(size=(0.5, 1.0, 3.0), collision_props=sim.CollisionPropertiesCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(4.0, 1.0, 1.5)),
    )
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/drone/camera",
        height=64,
        width=64,
        data_types=["distance_to_image_plane"],
        offset=CameraCfg.OffsetCfg(pos=(0.16, 0.0, 0.0), convention="world"),
        spawn=sim.PinholeCameraCfg(
            focal_length=12.0,
            horizontal_aperture=24.0,
            clipping_range=(0.05, 10.0),
        ),
        renderer_cfg=IsaacRtxRendererCfg(),
    )
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/drone")


@configclass
class PointToPointCfg(DirectRLEnvCfg):
    num_rerenders_on_reset = 1
    decimation = 10
    episode_length_s = 20.0
    action_space = 4
    observation_space = {"image": [64, 64, 1], "state": 9}
    state_space = 0
    sim = sim.SimulationCfg(dt=0.005, render_interval=10, physics=PhysxCfg())
    scene = SceneCfg(num_envs=1, env_spacing=20.0, replicate_physics=True)
    goal = (6.0, 0.0, 1.0)
    speed = (1.5, 1.5, 0.5)
    yaw_rate = 1.5
    response_time = 0.15
    clearance = 0.25
    goal_radius = 0.35


class PointToPointEnv(DirectRLEnv):
    """Fly a velocity-controlled rigid body to a fixed goal."""

    def __init__(self, cfg: PointToPointCfg, **kwargs) -> None:
        super().__init__(cfg, **kwargs)
        self.drone = self.scene["drone"]
        self.goal = torch.tensor(cfg.goal, device=self.device) + self.scene.env_origins
        self.speed = torch.tensor(cfg.speed, device=self.device)
        boxes = [cfg.scene.box1.init_state.pos, cfg.scene.box2.init_state.pos]
        self.box_pos = torch.tensor(boxes, device=self.device)
        self.box_half = torch.tensor(cfg.scene.box1.spawn.size, device=self.device) / 2
        self.actions = torch.zeros(self.num_envs, 4, device=self.device)
        self.previous_distance = torch.zeros(self.num_envs, device=self.device)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Clip normalized body velocity and yaw rate commands [B, 4]."""
        self.actions = actions.clamp(-1, 1)

    def _apply_action(self) -> None:
        # apply forces so the IMU sees the acceleration produced by the controller
        velocity = self.drone.data.root_com_vel_w.torch
        target = torch.zeros_like(velocity)
        velocity_b = self.actions[:, :3] * self.speed
        target[:, :3] = quat_apply(self.drone.data.root_link_quat_w.torch, velocity_b)
        target[:, 5] = self.actions[:, 3] * self.cfg.yaw_rate
        acceleration = (target - velocity) / self.cfg.response_time
        force = acceleration[:, :3].clone()
        force[:, 2] += 9.81
        # the 1 kg box has Izz = (0.3^2 + 0.3^2) / 12
        torque = acceleration[:, 3:] * 0.015
        self.drone.permanent_wrench_composer.set_forces_and_torques_index(
            forces=force[:, None], torques=torque[:, None], is_global=True
        )

    def _get_observations(self) -> dict:
        """Return depth in meters [B, 64, 64, 1] and body-frame state [B, 9]."""
        depth = self.scene["camera"].data.output["distance_to_image_plane"]
        imu = self.scene["imu"].data
        goal_b = quat_apply_inverse(
            self.drone.data.root_link_quat_w.torch,
            self.goal - self.drone.data.root_link_pos_w.torch,
        )
        # acceleration [m/s^2], angular velocity [rad/s], relative goal [m]
        state = torch.cat((imu.lin_acc_b.torch, imu.ang_vel_b.torch, goal_b), dim=-1)
        return {"policy": {"image": depth, "state": state}}

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.drone.data.root_link_pos_w.torch - self.scene.env_origins
        distance = (self.goal - self.drone.data.root_link_pos_w.torch).norm(dim=-1)
        # sphere-to-box clearance gives a small margin before physical contact
        delta = (pos[:, None] - self.box_pos).abs() - self.box_half
        hit = delta.clamp_min(0).norm(dim=-1).amin(dim=-1) < self.cfg.clearance
        outside = (pos[:, 0] < -1) | (pos[:, 0] > 7) | (pos[:, 1].abs() > 3)
        outside |= (pos[:, 2] < 0.3) | (pos[:, 2] > 2)
        self.failed = hit | outside
        self.success = (distance < self.cfg.goal_radius) & ~self.failed
        return self.failed | self.success, self.episode_length_buf >= self.max_episode_length

    def _get_rewards(self) -> torch.Tensor:
        distance = (self.goal - self.drone.data.root_link_pos_w.torch).norm(dim=-1)
        reward = self.previous_distance - distance - 0.01
        reward += 10 * self.success.float() - 5 * self.failed.float()
        self.previous_distance = distance
        return reward

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        super()._reset_idx(env_ids)
        pose = self.drone.data.default_root_pose.torch[env_ids].clone()
        pose[:, :3] += self.scene.env_origins[env_ids]
        self.drone.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        velocity = torch.zeros(len(env_ids), 6, device=self.device)
        self.drone.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
        self.previous_distance[env_ids] = (self.goal[env_ids] - pose[:, :3]).norm(dim=-1)
        self.actions[env_ids] = 0
