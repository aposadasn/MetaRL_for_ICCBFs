from .agent import GRUActorCritic, Mamba2ActorCritic
from .ppo import Mamba2PPO, RecurrentPPO


# Lazy imports to avoid pulling in mamba_ssm (CUDA) at import time
def __getattr__(name):
    if name in ("Mamba2SAC", "RecurrentSAC"):
        from .sac import RecurrentSAC
        return RecurrentSAC
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
