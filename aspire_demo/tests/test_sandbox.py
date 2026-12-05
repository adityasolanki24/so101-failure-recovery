import pytest

from harness.sandbox_worker import Interpreter


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "open('/etc/passwd')",
        "__import__('os')",
        "observe.__globals__",
        "x = ().__class__",
        "exec('pass')",
        "while True: pass",
        "def run(): pass",
        "x = [v for v in range(3)]",
        "x = lambda: 1",
        "getattr(observe, 'x')",
        "set_gripper(**{'opening': 1})",
        "x=2**900000000",
        "x=f'{1}'",
    ],
)
def test_rejects_arbitrary_python_before_rpc(code):
    calls = []
    with pytest.raises((ValueError, SyntaxError)):
        Interpreter(code, lambda *a: calls.append(a)).run()
    assert calls == []


def test_bounded_dynamic_program():
    calls = []

    def rpc(name, args, kwargs):
        calls.append((name, args, kwargs))
        return {"xyz": [0.2, -0.05, 0.015]}

    Interpreter(
        'p=localize_object("red cube")\nfor i in range(2):\n    move_to_pose([p["xyz"][0],p["xyz"][1],.08])\n',
        rpc,
    ).run()
    assert calls[1][1] == [[0.2, -0.05, 0.08]]
    assert len(calls) == 3


@pytest.mark.parametrize(
    "code",
    [
        "for i in range(101): pass",
        "x = 'x' * 100000000",
        "for i in range(100):\n for j in range(100):\n  for k in range(100):\n   pass",
    ],
)
def test_budgets(code):
    with pytest.raises((ValueError, RuntimeError)):
        Interpreter(code, lambda *a: None).run()
