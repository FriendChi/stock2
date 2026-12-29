from dataclasses import dataclass
import hashlib
import re

import numpy as np

from factor_mining.operators import OPERATOR_REGISTRY, InvalidExpressionError, get_operator


TOKEN_PATTERN = re.compile(r"\s*([(),]|[^(),\s]+)")


@dataclass(frozen=True)
class Node:
    name: str
    children: tuple = ()
    window: int = None

    def __str__(self):
        return to_string(self)


def field(name):
    name = str(name)
    if name in OPERATOR_REGISTRY:
        raise InvalidExpressionError(f"字段名与算子名冲突: {name}")
    return Node(name)


def op(name, *children, window=None):
    spec = get_operator(name)
    if len(children) != spec.arity:
        raise InvalidExpressionError(f"{name} 需要 {spec.arity} 个输入，当前 {len(children)} 个。")
    if spec.has_window:
        if window is None:
            raise InvalidExpressionError(f"{name} 缺少窗口参数。")
        window = int(window)
        if window < spec.min_window:
            raise InvalidExpressionError(f"{name} 窗口不能小于 {spec.min_window}，当前 {window}。")
    elif window is not None:
        raise InvalidExpressionError(f"{name} 不接受窗口参数。")
    return Node(str(name), tuple(children), window)


def is_field_node(node):
    return len(node.children) == 0 and node.name not in OPERATOR_REGISTRY


def to_string(node):
    if is_field_node(node):
        return node.name
    argument_list = [to_string(child) for child in node.children]
    if node.window is not None:
        argument_list.append(str(int(node.window)))
    return f"{node.name}({', '.join(argument_list)})"


def to_dict(node):
    if is_field_node(node):
        return {"field": node.name}
    payload = {"op": node.name, "children": [to_dict(child) for child in node.children]}
    if node.window is not None:
        payload["window"] = int(node.window)
    return payload


def from_dict(payload):
    if "field" in payload:
        return field(payload["field"])
    return op(payload["op"], *[from_dict(child) for child in payload.get("children", [])], window=payload.get("window"))


def parse(text):
    token_list = TOKEN_PATTERN.findall(str(text))
    if "".join(token_list) != re.sub(r"\s+", "", str(text)):
        raise InvalidExpressionError(f"表达式包含非法字符: {text}")
    position = [0]

    def peek():
        return token_list[position[0]] if position[0] < len(token_list) else None

    def consume(expected=None):
        token = peek()
        if token is None:
            raise InvalidExpressionError(f"表达式意外结束: {text}")
        if expected is not None and token != expected:
            raise InvalidExpressionError(f"期望 {expected}，实际 {token}: {text}")
        position[0] += 1
        return token

    def parse_node():
        token = consume()
        if token in {"(", ")", ","}:
            raise InvalidExpressionError(f"非法位置的符号 {token}: {text}")
        if peek() != "(":
            if token in OPERATOR_REGISTRY:
                raise InvalidExpressionError(f"算子 {token} 缺少参数: {text}")
            return field(token)
        spec = get_operator(token)
        consume("(")
        children = []
        for index in range(spec.arity):
            if index > 0:
                consume(",")
            children.append(parse_node())
        window = None
        if spec.has_window:
            consume(",")
            window_token = consume()
            if not window_token.isdigit():
                raise InvalidExpressionError(f"窗口参数必须为整数: {window_token}")
            window = int(window_token)
        consume(")")
        return op(token, *children, window=window)

    node = parse_node()
    if peek() is not None:
        raise InvalidExpressionError(f"表达式尾部存在多余内容: {text}")
    return node


def canonicalize(node):
    if is_field_node(node):
        return node
    children = tuple(canonicalize(child) for child in node.children)
    spec = get_operator(node.name)
    if spec.commutative:
        children = tuple(sorted(children, key=to_string))
    if node.name == "neg" and children[0].name == "neg" and not is_field_node(children[0]):
        return children[0].children[0]
    if node.name == "abs" and children[0].name in {"abs", "neg"} and not is_field_node(children[0]):
        return canonicalize(Node("abs", children[0].children, None))
    return Node(node.name, children, node.window)


def structure_hash(node):
    return hashlib.sha256(to_string(canonicalize(node)).encode("utf-8")).hexdigest()


def depth(node):
    if is_field_node(node):
        return 1
    return 1 + max(depth(child) for child in node.children)


def node_count(node):
    if is_field_node(node):
        return 1
    return 1 + sum(node_count(child) for child in node.children)


def field_list(node):
    if is_field_node(node):
        return [node.name]
    output = []
    for child in node.children:
        for name in field_list(child):
            if name not in output:
                output.append(name)
    return output


def lookback(node):
    if is_field_node(node):
        return 0
    child_lookback = max(lookback(child) for child in node.children)
    if node.window is None:
        return child_lookback
    return child_lookback + int(node.window)


def infer_type(node, field_types, mode="time_series"):
    if is_field_node(node):
        if node.name not in field_types:
            raise InvalidExpressionError(f"未知字段: {node.name}")
        return field_types[node.name]
    spec = get_operator(node.name)
    if spec.cs_only and mode != "cross_sectional":
        raise InvalidExpressionError(f"算子 {node.name} 仅支持横截面模式。")
    child_type_list = [infer_type(child, field_types, mode) for child in node.children]
    return spec.type_rule(child_type_list)


def validate(node, field_types, mode, ast_config):
    output_type = infer_type(node, field_types, mode)
    if depth(node) > int(ast_config["max_depth"]):
        raise InvalidExpressionError(f"表达式深度超限: {depth(node)}")
    if node_count(node) > int(ast_config["max_nodes"]):
        raise InvalidExpressionError(f"表达式节点数超限: {node_count(node)}")
    if output_type not in set(ast_config["final_allowed_type_list"]):
        raise InvalidExpressionError(f"表达式最终类型不允许: {output_type}")
    return output_type


def evaluate(node, fields, cache=None):
    if cache is None:
        cache = {}
    key = to_string(node)
    if key in cache:
        return cache[key]
    if is_field_node(node):
        if node.name not in fields:
            raise InvalidExpressionError(f"未知字段: {node.name}")
        values = np.asarray(fields[node.name], dtype=float)
    else:
        spec = get_operator(node.name)
        argument_list = [evaluate(child, fields, cache) for child in node.children]
        if spec.has_window:
            argument_list.append(int(node.window))
        values = spec.func(*argument_list)
    cache[key] = values
    return values


def iter_paths(node, path=()):
    yield path, node
    for index, child in enumerate(node.children):
        yield from iter_paths(child, path + (index,))


def get_subtree(node, path):
    for index in path:
        node = node.children[index]
    return node


def replace_subtree(node, path, new_subtree):
    if len(path) == 0:
        return new_subtree
    children = list(node.children)
    children[path[0]] = replace_subtree(children[path[0]], path[1:], new_subtree)
    return Node(node.name, tuple(children), node.window)


def window_neighbor_list(window, window_list, min_window):
    candidate_list = sorted(set(int(item) for item in window_list) | {int(window)})
    position = candidate_list.index(int(window))
    neighbor_list = []
    for offset in (-1, 1):
        neighbor_position = position + offset
        if 0 <= neighbor_position < len(candidate_list) and candidate_list[neighbor_position] >= min_window:
            neighbor_list.append(candidate_list[neighbor_position])
    return neighbor_list


def build_perturbation_list(node, window_list, max_variants=4, min_perturb_window=2):
    variant_list = []
    for path, subtree in iter_paths(node):
        if subtree.window is None or int(subtree.window) < int(min_perturb_window):
            continue
        spec = get_operator(subtree.name)
        for neighbor in window_neighbor_list(subtree.window, window_list, max(spec.min_window, int(min_perturb_window))):
            variant_list.append(replace_subtree(node, path, Node(subtree.name, subtree.children, neighbor)))
            if len(variant_list) >= int(max_variants):
                return variant_list
    return variant_list
