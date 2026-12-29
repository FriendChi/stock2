from factor_mining.evaluator import (
    STAGE_L2_PASSED,
    apply_multiple_testing,
    select_orthogonal,
    summarize_stage_counts,
)


class MiningObserver:
    def on_event(self, event_name, payload):
        return None


class ConsoleObserver(MiningObserver):
    def on_event(self, event_name, payload):
        if event_name == "start":
            print(f"[{payload['miner']}] 开始挖掘 mode={payload['mode']} candidates={payload.get('candidate_count', '-')}")
        elif event_name == "progress":
            print(f"[{payload['miner']}] 已评估 {payload['done']}/{payload['total']} l2_passed={payload['l2_passed']}")
        elif event_name == "generation":
            print(
                f"[gp] gen={payload['generation']} best={payload['best_fitness']:.4f} "
                f"mean={payload['mean_fitness']:.4f} trials={payload['trials']} hof={payload['hall_of_fame']}"
            )
        elif event_name == "early_stop":
            print(f"[gp] 早停于第 {payload['generation']} 代")
        elif event_name == "finish":
            print(f"[{payload['miner']}] 完成 trials={payload['trials']} stage_counts={payload['stage_counts']}")


class BaseFactorMiner:
    name = "base"

    def __init__(self, evaluator, config, observer_list=None):
        self.evaluator = evaluator
        self.config = config
        self.observer_list = list(observer_list or [])

    def notify(self, event_name, payload):
        payload = dict(payload)
        payload.setdefault("miner", self.name)
        for observer in self.observer_list:
            observer.on_event(event_name, payload)

    def mine(self):
        raise NotImplementedError

    def passed_records(self):
        return [record for record in self.evaluator.record_cache.values() if record["stage"] == STAGE_L2_PASSED]


def finalize_mining(evaluator, record_list, config):
    eval_config = config["evaluator"]
    selected_list = select_orthogonal(record_list, float(eval_config["max_abs_corr"]), int(eval_config["min_obs"]))
    apply_multiple_testing(selected_list, evaluator.trial_count, float(eval_config["l3_alpha"]), str(eval_config["l3_method"]))
    return {
        "trials": int(evaluator.trial_count),
        "stage_counts": summarize_stage_counts(evaluator.record_cache.values()),
        "l2_passed_count": len([record for record in record_list if record["stage"] == STAGE_L2_PASSED]),
        "selected": selected_list,
    }
