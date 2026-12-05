"""Summarise a gate suite run: `py scripts/gate_summary.py SUITE_RUN_ID` (or pipe `antioch suite show ID --json`)."""
import json
import subprocess
import sys


def load(arg: str | None) -> dict:
    if arg in (None, "-"):
        return json.load(sys.stdin)
    out = subprocess.run(["antioch", "suite", "show", arg, "--json"], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def rows(suite: dict):
    for child in suite.get("runs") or suite.get("scenario_runs") or suite.get("children") or []:
        res = child.get("results") or {}
        yield child, res


def main():
    suite = load(sys.argv[1] if len(sys.argv) > 1 else None)
    table = []
    for child, res in rows(suite):
        checks = {c["criterion"]: c["passed"] for c in res.get("checks", [])}
        table.append((res.get("layout_id"), res.get("split", "?"), res.get("policy", "?"),
                      bool(checks) and all(checks.values()), res.get("success_time_s"),
                      child.get("state") or child.get("outcome"), child.get("id") or child.get("run_id")))
    table.sort(key=lambda r: (r[0] is None, r[0]))
    for lay, split, pol, ok, t, state, rid in table:
        ts = f"{t:5.1f}s" if isinstance(t, (int, float)) else "   - "
        print(f"layout {lay}  {split:8s} {pol:8s} {'PASS' if ok else 'fail'}  {ts}  {state}  {rid}")
    for split in ("seen", "held_out"):
        sel = [r for r in table if r[1] == split]
        print(f"{split}: {sum(r[3] for r in sel)}/{len(sel)}")
    print(f"total: {sum(r[3] for r in table)}/{len(table)}")


if __name__ == "__main__":
    main()
