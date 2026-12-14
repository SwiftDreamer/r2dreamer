"""Check the depth camera, IMU and episode boundaries on two parallel flights."""

import hydra
import torch

import envs


def main() -> None:
    with hydra.initialize(config_path="../configs", version_base=None):
        config = hydra.compose(config_name="point_to_point", overrides=["env.env_num=2"])

    with envs.make_envs(config.env) as (env, _):
        task = env._unwrapped_env
        action = torch.zeros(2, 4, device=config.device)
        done = torch.ones(2, dtype=torch.bool, device=config.device)
        obs, done = env.step(action, done)
        assert obs["is_first"].all() and not done.any()
        assert obs["image"].shape == (2, 64, 64, 1) and obs["image"].dtype == torch.uint8
        assert obs["state"].shape == (2, 9)
        # the camera is 16 cm forward and the first box starts at x = 1.75 m
        depth = obs["image"][:, 32, 32, 0].float() * 10 / 255
        assert (depth - 1.59).abs().max() < 0.05

        obs, done = env.step(action, done)
        assert torch.allclose(obs["state"][0, :3], action.new_tensor([0, 0, 9.81]), atol=0.1)

        # fly into the first box while the other drone turns in place
        action[0, 0] = 1
        action[1, 3] = 1
        obs, done = env.step(action, done)
        assert obs["state"][0, 0] > 0
        for _ in range(40):
            obs, done = env.step(action, done)
            if done[0]:
                break
        assert done.tolist() == [True, False]
        assert obs["is_terminal"][0] and obs["reward"][0] < -4
        assert obs["image"][0, 32, 32, 0] < 10
        assert obs["state"][1, 5] > 1 and obs["state"][1, 7] < -1

        task.episode_length_buf[1] = task.max_episode_length - 1
        action.zero_()
        obs, done = env.step(action, done)
        assert obs["is_first"].flatten().tolist() == [True, False]
        assert obs["reward"][0] == 0
        assert (obs["image"][0, 32, 32, 0].float() * 10 / 255 - depth[0]).abs() < 0.05
        assert torch.allclose(obs["state"][0, -3:], action.new_tensor([6, 0, 0]), atol=0.01)
        assert done.tolist() == [False, True] and not obs["is_terminal"].any()

        # take a known path around both boxes
        for waypoint in [(0, -1.5, 1), (6, -1.5, 1), (6, 0, 1)]:
            target = task.scene.env_origins[0] + action.new_tensor(waypoint)
            for _ in range(160):
                delta = target - task.drone.data.root_link_pos_w.torch[0]
                if done[0] or delta.norm() < 0.2:
                    break
                action[0, :3] = (delta / task.speed).clamp(-1, 1)
                obs, done = env.step(action, done)
        assert done[0] and obs["is_terminal"][0] and obs["reward"][0] > 9
        print("Point-to-point checks passed.")


if __name__ == "__main__":
    main()
