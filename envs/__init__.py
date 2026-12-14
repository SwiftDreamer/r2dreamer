import atexit

from . import parallel, wrappers


def make_envs(config):
    suite = config.task.split("_", 1)[0]

    if suite == "isaaclab":
        return _make_isaaclab_envs(config)

    def env_constructor(idx):
        return lambda: make_env(config, idx)

    train_envs = parallel.ParallelEnv(env_constructor, config.env_num, config.device)
    eval_envs = (
        parallel.ParallelEnv(env_constructor, config.eval_episode_num, config.device)
        if config.eval_episode_num > 0
        else None
    )
    obs_space = train_envs.observation_space
    act_space = train_envs.action_space
    return train_envs, eval_envs, obs_space, act_space


def _make_isaaclab_envs(config):
    if int(config.eval_episode_num) > 0:
        raise ValueError(
            "IsaacLab environments do not support separate eval envs yet. Set eval_episode_num: 0 in the env config."
        )

    headless = getattr(config, "headless", True)
    sim_app = None
    sim_ctx = None

    try:
        from isaaclab.app import launch_simulation
    except ImportError:
        launch_simulation = None

    if launch_simulation is not None:
        # IsaacLab 3.0+: let launch_simulation pick kitless vs Kit automatically so Warp-rendered
        # tasks avoid starting Omniverse Kit RTX (which slows CUDA kernel launches ~12x).
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils import parse_env_cfg

        gym_id = str(config.task).split("_", 1)[1]
        env_cfg = parse_env_cfg(gym_id, device=config.device, num_envs=int(config.env_num))
        sim_ctx = launch_simulation(env_cfg, {"headless": headless})
        sim_ctx.__enter__()
        from envs.isaaclab import IsaacLabVecEnv, create_isaaclab_env

        raw_env = create_isaaclab_env(config, env_cfg=env_cfg)
    else:
        # IsaacLab 2.x fallback: AppLauncher must be created before any isaaclab.* module is imported.
        from isaaclab.app import AppLauncher

        launcher = AppLauncher(headless=headless, enable_cameras=True)
        sim_app = launcher.app
        from envs.isaaclab import IsaacLabVecEnv, create_isaaclab_env

        raw_env = create_isaaclab_env(config)

    depth_range = getattr(config, "depth_range", None)
    train_envs = IsaacLabVecEnv(
        raw_env,
        simulation_app=sim_app,
        sim_ctx=sim_ctx,
        image_size=tuple(config.size),
        depth_range=tuple(depth_range) if depth_range is not None else None,
    )

    atexit.register(train_envs.close)

    eval_envs = None  # Not supported yet for IsaacLab.

    obs_space = train_envs.observation_space
    act_space = train_envs.action_space
    return train_envs, eval_envs, obs_space, act_space


def make_env(config, id):
    suite, task = config.task.split("_", 1)
    if suite == "dmc":
        import envs.dmc as dmc

        env = dmc.DeepMindControl(task, config.action_repeat, config.size, seed=config.seed + id)
        env = wrappers.NormalizeActions(env)
    elif suite == "atari":
        import envs.atari as atari

        env = atari.Atari(
            task,
            config.action_repeat,
            config.size,
            gray=config.gray,
            noops=config.noops,
            lives=config.lives,
            sticky=config.sticky,
            actions=config.actions,
            length=config.time_limit,
            pooling=config.pooling,
            aggregate=config.aggregate,
            resize=config.resize,
            autostart=config.autostart,
            clip_reward=config.clip_reward,
            seed=config.seed + id,
        )
        env = wrappers.OneHotAction(env)
    elif suite == "memorymaze":
        from envs.memorymaze import MemoryMaze

        env = MemoryMaze(task, seed=config.seed + id)
        env = wrappers.OneHotAction(env)
    elif suite == "crafter":
        import envs.crafter as crafter

        env = crafter.Crafter(task, config.size, seed=config.seed + id)
        env = wrappers.OneHotAction(env)
    elif suite == "metaworld":
        import envs.metaworld as metaworld

        env = metaworld.MetaWorld(
            task,
            config.action_repeat,
            config.size,
            config.camera,
            config.seed + id,
        )
    else:
        raise NotImplementedError(suite)
    env = wrappers.TimeLimit(env, config.time_limit // config.action_repeat)
    return wrappers.Dtype(env)
