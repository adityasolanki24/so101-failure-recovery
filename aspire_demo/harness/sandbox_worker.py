"""Capability interpreter for a bounded Python subset. Generated text is NEVER eval/exec'd.

Only explicitly handled AST forms can execute. The worker has no credentials in its
process environment. The only connection to the simulator is JSON RPC over stdio.
"""

import ast
import json
import math
import operator
import sys

TOOLS = {"observe", "localize_object", "move_to_pose", "set_gripper", "get_robot_state"}
PURE = {"range", "min", "max", "abs", "len", "round"}
ALLOWED = (
    ast.Module,
    ast.Assign,
    ast.Expr,
    ast.If,
    ast.For,
    ast.Pass,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.keyword,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


class Interpreter:
    def __init__(self, code, rpc):
        if not isinstance(code, str) or len(code) > 24000:
            raise ValueError("policy_too_large")
        self.tree = ast.parse(code)
        nodes = list(ast.walk(self.tree))
        if len(nodes) > 2500:
            raise ValueError("AST_too_large")
        for node in nodes:
            if not isinstance(node, ALLOWED):
                raise ValueError(f"forbidden_syntax: {type(node).__name__}")
            if isinstance(node, ast.Name) and node.id.startswith("_"):
                raise ValueError("private_names_forbidden")
            if isinstance(node, ast.Call):
                if (
                    not isinstance(node.func, ast.Name)
                    or node.func.id not in TOOLS | PURE
                    or any(k.arg is None for k in node.keywords)
                ):
                    raise ValueError("call_not_in_capability_allowlist")
        self.variables = {}
        self.rpc = rpc
        self.budget = 20000

    def checked(self, value):
        if isinstance(value, (int, float)) and (
            not math.isfinite(value) or abs(value) > 1e9
        ):
            raise ValueError("numeric_limit")
        if isinstance(value, (str, list, tuple, dict)) and len(value) > 8192:
            raise ValueError("container_limit")
        return value

    def tick(self):
        self.budget -= 1
        if self.budget < 0:
            raise RuntimeError("instruction_budget_exceeded")

    def expr(self, n):
        self.tick()
        if isinstance(n, ast.Constant):
            return self.checked(n.value)
        if isinstance(n, ast.Name):
            return self.variables[n.id]
        if isinstance(n, ast.List):
            return [self.expr(x) for x in n.elts]
        if isinstance(n, ast.Tuple):
            return tuple(self.expr(x) for x in n.elts)
        if isinstance(n, ast.Dict):
            return {self.expr(k): self.expr(v) for k, v in zip(n.keys, n.values)}
        if isinstance(n, ast.Slice):
            return slice(
                *(
                    self.expr(x) if x is not None else None
                    for x in [n.lower, n.upper, n.step]
                )
            )
        if isinstance(n, ast.Subscript):
            return self.expr(n.value)[self.expr(n.slice)]
        if isinstance(n, ast.UnaryOp):
            fn = {
                ast.USub: operator.neg,
                ast.UAdd: operator.pos,
                ast.Not: operator.not_,
            }[type(n.op)]
            return self.checked(fn(self.expr(n.operand)))
        if isinstance(n, ast.BinOp):
            a, b = self.expr(n.left), self.expr(n.right)
            if isinstance(n.op, ast.Mult) and (
                isinstance(a, (str, list, tuple)) or isinstance(b, (str, list, tuple))
            ):
                if not (
                    (isinstance(a, int) and abs(a) <= 100)
                    or (isinstance(b, int) and abs(b) <= 100)
                ):
                    raise ValueError("repetition_limit")
            fn = {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
                ast.Div: operator.truediv,
            }[type(n.op)]
            return self.checked(fn(a, b))
        if isinstance(n, ast.BoolOp):
            result = None
            for v in n.values:
                result = self.expr(v)
                if isinstance(n.op, ast.And) and not result:
                    break
                if isinstance(n.op, ast.Or) and result:
                    break
            return result
        if isinstance(n, ast.Compare):
            left = self.expr(n.left)
            for op, right in zip(n.ops, n.comparators):
                right = self.expr(right)
                fn = {
                    ast.Eq: operator.eq,
                    ast.NotEq: operator.ne,
                    ast.Lt: operator.lt,
                    ast.LtE: operator.le,
                    ast.Gt: operator.gt,
                    ast.GtE: operator.ge,
                }[type(op)]
                if not fn(left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.Call):
            name = n.func.id
            args = [self.expr(x) for x in n.args]
            kw = {x.arg: self.expr(x.value) for x in n.keywords}
            if name in TOOLS:
                self.current_line = n.lineno
                return self.rpc(name, args, kw)
            if name == "range":
                result = range(*args, **kw)
                if len(result) > 100:
                    raise ValueError("range_limit")
                return list(result)
            fn = {"min": min, "max": max, "abs": abs, "len": len, "round": round}[name]
            return self.checked(fn(*args, **kw))
        raise ValueError(f"unsupported_expression: {type(n).__name__}")

    def assign(self, target, value):
        if isinstance(target, ast.Name):
            if target.id in TOOLS | PURE:
                raise ValueError("reserved_name")
            self.variables[target.id] = value
        elif isinstance(target, (ast.List, ast.Tuple)):
            if len(target.elts) != len(value):
                raise ValueError("unpack_length")
            for t, v in zip(target.elts, value):
                self.assign(t, v)
        else:
            raise ValueError("assignment_target_forbidden")

    def block(self, statements):
        for n in statements:
            self.tick()
            if isinstance(n, ast.Assign):
                v = self.expr(n.value)
                for target in n.targets:
                    self.assign(target, v)
            elif isinstance(n, ast.Expr):
                self.expr(n.value)
            elif isinstance(n, ast.If):
                self.block(n.body if self.expr(n.test) else n.orelse)
            elif isinstance(n, ast.For):
                it = self.expr(n.iter)
                if not isinstance(it, (list, tuple)) or len(it) > 100:
                    raise ValueError("loop_limit")
                for v in it:
                    self.assign(n.target, v)
                    self.block(n.body)
                self.block(n.orelse)
            elif isinstance(n, ast.Pass):
                pass
            else:
                raise ValueError("unsupported_statement")

    def run(self):
        self.block(self.tree.body)


def main():
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_AS, (192 * 1024 * 1024, 192 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))

    def rpc(name, args, kwargs):
        print(
            json.dumps(
                {
                    "tool": name,
                    "args": args,
                    "kwargs": kwargs,
                    "line": interpreter.current_line,
                }
            ),
            flush=True,
        )
        result = json.loads(sys.stdin.readline())
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["result"]

    try:
        code = json.loads(sys.stdin.readline())["code"]
        interpreter = Interpreter(code, rpc)
        interpreter.run()
        print(json.dumps({"done": True}), flush=True)
    except Exception as e:
        print(
            json.dumps({"done": False, "error": f"{type(e).__name__}: {e}"}), flush=True
        )


if __name__ == "__main__":
    main()
