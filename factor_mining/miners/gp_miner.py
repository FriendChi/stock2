from concurrent.futures import ProcessPoolExecutor
import random

from factor_mining import ast_engine
from factor_mining.evaluator import INVALID_FITNESS, STAGE_L2_PASSED, build_evaluator
from factor_mining.miners.base import BaseFactorMiner
from factor_mining.operators import InvalidExpressionError, get_operator, resolve_operator_list


_WORKER_EVALUATOR = None


def _init_worker(panel, config, reference_values):
    global _WORKER_EVALUATOR
    _WORKER_EVALUATOR = build_evaluator(panel, config, reference_values=reference_values)


def _evaluate_node_in_worker(node_dict):
    return _WORKER_EVALUATOR.evaluate_uncached(ast_engine.from_dict(node_dict))


class GPMiner(BaseFactorMiner):
    name = "gp"

    def __init__(self, evaluator, config, observer_list=None, seed_nodes=None):
        super().__init__(evaluator, config, observer_list)
        self.gp_config = dict(config["gp"])
        self.ast_config = dict(config["ast"])
        self.rng = random.Random(int(config["seed"]))
        self.field_types = dict(evaluator.panel.field_types)
        self.field_names = list(self.field_types.keys())
        self.operator_list = resolve_operator_list(evaluator.mode)
        self.window_list = list(self.ast_config["windows"])
        self.seed_nodes = list(seed_nodes or [])

    def _pick_window(self, spec):
        valid_windows = [window for window in self.window_list if window >= spec.min_window]
        if len(valid_windows) == 0:
            return None
        return int(self.rng.choice(valid_windows))

    def _random_tree(self, max_depth, grow=True):
        if max_depth <= 1 or (grow and self.rng.random() < 0.3):
            return ast_engine.field(self.rng.choice(self.field_names))
        for _ in range(12):
            spec = self.rng.choice(self.operator_list)
            window = self._pick_window(spec) if spec.has_window else None
            if spec.has_window and window is None:
                continue
            children = [self._random_tree(max_depth - 1, grow=grow) for _ in range(spec.arity)]
            try:
                node = ast_engine.op(spec.name, *children, window=window)
                ast_engine.infer_type(node, self.field_types, self.evaluator.mode)
                return node
            except InvalidExpressionError:
                continue
        return ast_engine.field(self.rng.choice(self.field_names))

    def _generate_valid_individual(self, max_depth=None):
        max_depth = int(max_depth or self.gp_config["init_max_depth"])
        for _ in range(int(self.gp_config["max_retry"])):
            target_depth = self.rng.randint(2, max(2, max_depth))
            node = self._random_tree(target_depth, grow=bool(self.rng.random() < 0.5))
            try:
                ast_engine.validate(node, self.field_types, self.evaluator.mode, self.ast_config)
                return ast_engine.canonicalize(node)
            except InvalidExpressionError:
                continue
        return None

    def _node_type_map(self, node):
        type_map = {}
        for path, subtree in ast_engine.iter_paths(node):
            try:
                node_type = ast_engine.infer_type(subtree, self.field_types, self.evaluator.mode)
            except InvalidExpressionError:
                continue
            type_map.setdefault(node_type, []).append((path, subtree))
        return type_map

    def _crossover(self, parent_a, parent_b):
        map_a = self._node_type_map(parent_a)
        map_b = self._node_type_map(parent_b)
        common_types = [node_type for node_type in map_a if node_type in map_b]
        if len(common_types) == 0:
            return None
        for _ in range(int(self.gp_config["max_retry"])):
            chosen_type = self.rng.choice(common_types)
            path_a, _ = self.rng.choice(map_a[chosen_type])
            _, subtree_b = self.rng.choice(map_b[chosen_type])
            child = ast_engine.replace_subtree(parent_a, path_a, subtree_b)
            try:
                ast_engine.validate(child, self.field_types, self.evaluator.mode, self.ast_config)
                return ast_engine.canonicalize(child)
            except InvalidExpressionError:
                continue
        return None

    def _mutate_window(self, node):
        window_paths = [(path, subtree) for path, subtree in ast_engine.iter_paths(node) if subtree.window is not None]
        if len(window_paths) == 0:
            return None
        path, subtree = self.rng.choice(window_paths)
        spec = get_operator(subtree.name)
        valid_windows = [w for w in self.window_list if w >= spec.min_window and w != subtree.window]
        if len(valid_windows) == 0:
            return None
        new_node = ast_engine.replace_subtree(node, path, ast_engine.Node(subtree.name, subtree.children, int(self.rng.choice(valid_windows))))
        try:
            ast_engine.validate(new_node, self.field_types, self.evaluator.mode, self.ast_config)
            return ast_engine.canonicalize(new_node)
        except InvalidExpressionError:
            return None

    def _mutate_point(self, node):
        op_paths = [(path, subtree) for path, subtree in ast_engine.iter_paths(node) if not ast_engine.is_field_node(subtree)]
        if len(op_paths) == 0:
            return None
        path, subtree = self.rng.choice(op_paths)
        current_spec = get_operator(subtree.name)
        same_arity_specs = [
            spec
            for spec in self.operator_list
            if spec.arity == current_spec.arity and spec.has_window == current_spec.has_window and spec.name != current_spec.name
        ]
        self.rng.shuffle(same_arity_specs)
        for spec in same_arity_specs:
            window = subtree.window
            if spec.has_window and (window is None or window < spec.min_window):
                window = self._pick_window(spec)
                if window is None:
                    continue
            candidate = ast_engine.replace_subtree(node, path, ast_engine.Node(spec.name, subtree.children, window))
            try:
                ast_engine.validate(candidate, self.field_types, self.evaluator.mode, self.ast_config)
                return ast_engine.canonicalize(candidate)
            except InvalidExpressionError:
                continue
        return None

    def _mutate_subtree(self, node):
        path_list = list(ast_engine.iter_paths(node))
        for _ in range(int(self.gp_config["max_retry"])):
            path, _ = self.rng.choice(path_list)
            remaining_depth = max(1, int(self.ast_config["max_depth"]) - len(path))
            replacement = self._random_tree(remaining_depth, grow=True)
            candidate = ast_engine.replace_subtree(node, path, replacement)
            try:
                ast_engine.validate(candidate, self.field_types, self.evaluator.mode, self.ast_config)
                return ast_engine.canonicalize(candidate)
            except InvalidExpressionError:
                continue
        return None

    def _mutate(self, node):
        roll = self.rng.random()
        if roll < 0.35:
            mutated = self._mutate_window(node)
            if mutated is not None:
                return mutated
        if roll < 0.7:
            mutated = self._mutate_point(node)
            if mutated is not None:
                return mutated
        return self._mutate_subtree(node)

    def _tournament_select(self, evaluated_population):
        size = min(int(self.gp_config["tournament_size"]), len(evaluated_population))
        contenders = self.rng.sample(evaluated_population, size)
        contenders.sort(key=lambda pair: (-pair[1]["fitness"], pair[1]["hash"]))
        return contenders[0][0]

    def _init_population(self):
        population_size = int(self.gp_config["population_size"])
        population = []
        seen_hashes = set()
        for seed_node in self.seed_nodes:
            try:
                canonical = ast_engine.canonicalize(seed_node)
                ast_engine.validate(canonical, self.field_types, self.evaluator.mode, self.ast_config)
            except InvalidExpressionError:
                continue
            node_hash = ast_engine.structure_hash(canonical)
            if node_hash not in seen_hashes:
                seen_hashes.add(node_hash)
                population.append(canonical)
            if len(population) >= population_size:
                return population
        attempts = 0
        max_attempts = population_size * int(self.gp_config["max_retry"])
        while len(population) < population_size and attempts < max_attempts:
            attempts += 1
            node = self._generate_valid_individual()
            if node is None:
                continue
            node_hash = ast_engine.structure_hash(node)
            if node_hash not in seen_hashes:
                seen_hashes.add(node_hash)
                population.append(node)
        return population

    def _evaluate_population(self, population, executor=None):
        if executor is None:
            return [(node, self.evaluator.evaluate(node)) for node in population]
        node_hash_list = []
        pending_nodes = []
        pending_hashes = set()
        for node in population:
            canonical = ast_engine.canonicalize(node)
            node_hash = ast_engine.structure_hash(canonical)
            node_hash_list.append(node_hash)
            if node_hash not in self.evaluator.record_cache and node_hash not in pending_hashes:
                pending_hashes.add(node_hash)
                pending_nodes.append(canonical)
        if len(pending_nodes) > 0:
            payload_list = [ast_engine.to_dict(node) for node in pending_nodes]
            for record in executor.map(_evaluate_node_in_worker, payload_list):
                self.evaluator.trial_count += 1
                self.evaluator.record_cache[record["hash"]] = record
        return [(node, self.evaluator.record_cache[node_hash]) for node, node_hash in zip(population, node_hash_list)]

    def mine(self):
        population = self._init_population()
        self.notify("start", {"mode": self.evaluator.mode, "candidate_count": len(population)})
        if len(population) == 0:
            return []
        generations = int(self.gp_config["generations"])
        elite_size = int(self.gp_config["elite_size"])
        patience = int(self.gp_config["patience"])
        population_size = int(self.gp_config["population_size"])
        crossover_rate = float(self.gp_config["crossover_rate"])
        mutation_rate = float(self.gp_config["mutation_rate"])
        n_jobs = int(self.gp_config.get("n_jobs", 1))

        best_fitness = INVALID_FITNESS
        no_improve_count = 0
        hall_of_fame = {}

        executor = None
        if n_jobs > 1:
            try:
                executor = ProcessPoolExecutor(
                    max_workers=n_jobs,
                    initializer=_init_worker,
                    initargs=(self.evaluator.panel, self.evaluator.config, self.evaluator.reference_values),
                )
            except PermissionError:
                executor = None
        try:
            for generation in range(1, generations + 1):
                evaluated = self._evaluate_population(population, executor=executor)
                for _, record in evaluated:
                    if record["stage"] == STAGE_L2_PASSED:
                        hall_of_fame[record["hash"]] = record
                evaluated.sort(key=lambda pair: (-pair[1]["fitness"], pair[1]["hash"]))
                valid_fitness_list = [record["fitness"] for _, record in evaluated if record["fitness"] > INVALID_FITNESS / 2]
                gen_best = evaluated[0][1]["fitness"] if len(evaluated) > 0 else INVALID_FITNESS
                gen_mean = float(sum(valid_fitness_list) / len(valid_fitness_list)) if len(valid_fitness_list) > 0 else INVALID_FITNESS
                self.notify(
                    "generation",
                    {
                        "generation": generation,
                        "best_fitness": gen_best,
                        "mean_fitness": gen_mean,
                        "trials": self.evaluator.trial_count,
                        "hall_of_fame": len(hall_of_fame),
                    },
                )
                if gen_best > best_fitness + 1e-8:
                    best_fitness = gen_best
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                if no_improve_count >= patience or generation == generations:
                    if no_improve_count >= patience and generation < generations:
                        self.notify("early_stop", {"generation": generation})
                    break

                next_population = []
                seen_hashes = set()
                for node, _ in evaluated[:elite_size]:
                    node_hash = ast_engine.structure_hash(node)
                    if node_hash not in seen_hashes:
                        seen_hashes.add(node_hash)
                        next_population.append(node)

                attempts = 0
                max_attempts = population_size * 10
                while len(next_population) < population_size and attempts < max_attempts:
                    attempts += 1
                    roll = self.rng.random()
                    child = None
                    if roll < crossover_rate and len(evaluated) >= 2:
                        parent_a = self._tournament_select(evaluated)
                        parent_b = self._tournament_select(evaluated)
                        child = self._crossover(parent_a, parent_b)
                    elif roll < crossover_rate + mutation_rate:
                        parent = self._tournament_select(evaluated)
                        child = self._mutate(parent)
                    else:
                        child = self._generate_valid_individual(max_depth=int(self.ast_config["max_depth"]))
                    if child is None:
                        continue
                    node_hash = ast_engine.structure_hash(child)
                    if node_hash not in seen_hashes:
                        seen_hashes.add(node_hash)
                        next_population.append(child)
                population = next_population
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        return list(self.evaluator.record_cache.values())
