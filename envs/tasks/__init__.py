"""Isaac Lab tasks for drone navigation."""

import gymnasium as gym

gym.register(
    id="SwiftDreamer-PointToPoint",
    entry_point=f"{__name__}.point_to_point:PointToPointEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.point_to_point:PointToPointCfg"},
)
