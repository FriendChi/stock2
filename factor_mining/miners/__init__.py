from factor_mining.miners.base import BaseFactorMiner, ConsoleObserver, MiningObserver, finalize_mining
from factor_mining.miners.gp_miner import GPMiner
from factor_mining.miners.template_miner import TemplateMiner


MINER_REGISTRY = {
    "template": TemplateMiner,
    "gp": GPMiner,
}


def build_miner(miner_name, evaluator, config, observer_list=None, **kwargs):
    if miner_name not in MINER_REGISTRY:
        raise ValueError(f"未支持的挖掘器: {miner_name}")
    return MINER_REGISTRY[miner_name](evaluator, config, observer_list=observer_list, **kwargs)


__all__ = [
    "BaseFactorMiner",
    "ConsoleObserver",
    "GPMiner",
    "MiningObserver",
    "TemplateMiner",
    "build_miner",
    "finalize_mining",
]
