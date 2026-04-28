"""Core scaffolding for UserGym-style stochastic TBRM experiments."""

from .action_schema import (
    ActionSchema,
    MacroAction,
    ParsedAction,
    benchmark_action_schema,
    benchmark_valid_actions,
)
from .policy import MacroActionPolicyConfig, StochasticTBRMPolicy, make_rollout_policy
from .dmpo_adapter import (
    DMPODatasetConfig,
    dmpo_config_from_dict,
    load_dmpo_react_trajectories,
)
from .stochastic_tbrm import (
    StochasticTBRMConfig,
    StochasticTBRMModel,
    StochasticTBRMStepMetrics,
    StochasticTBRMTrainer,
    TrajectoryExample,
    TrajectoryReplayBuffer,
    TurnTransition,
)
from .sotopia_pi_adapter import (
    SotopiaPiDatasetConfig,
    load_sotopia_pi_trajectories,
    sotopia_pi_config_from_dict,
    summarize_sotopia_trajectories,
)
from .usergym_adapter import (
    UserGymAdapter,
    UserGymAdapterConfig,
    UserGymEnvironmentSpec,
    UserGymEpisodeRecord,
    UserGymStepRecord,
    available_usergym_benchmarks,
    make_usergym_env,
)

__all__ = [
    "ActionSchema",
    "DMPODatasetConfig",
    "MacroActionPolicyConfig",
    "MacroAction",
    "ParsedAction",
    "SotopiaPiDatasetConfig",
    "StochasticTBRMPolicy",
    "StochasticTBRMConfig",
    "StochasticTBRMModel",
    "StochasticTBRMStepMetrics",
    "StochasticTBRMTrainer",
    "TrajectoryExample",
    "TrajectoryReplayBuffer",
    "TurnTransition",
    "UserGymAdapter",
    "UserGymAdapterConfig",
    "UserGymEnvironmentSpec",
    "UserGymEpisodeRecord",
    "UserGymStepRecord",
    "available_usergym_benchmarks",
    "benchmark_action_schema",
    "benchmark_valid_actions",
    "dmpo_config_from_dict",
    "load_dmpo_react_trajectories",
    "load_sotopia_pi_trajectories",
    "make_rollout_policy",
    "make_usergym_env",
    "sotopia_pi_config_from_dict",
    "summarize_sotopia_trajectories",
]
