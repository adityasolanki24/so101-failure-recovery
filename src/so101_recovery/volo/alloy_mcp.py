"""Stand-in for Alloy's MCP server, over stdio, backed by LocalAlloyStore.

The real server is https://aus.usealloy.ai/mcp (streamable HTTP, OAuth sign-in) with the tools query_storage and
list_mesh_tables. This stand-in offers the same two tool names (SQL over the local index) plus VoLo helpers, so
Claude can be pointed at sim results before anyone has an Alloy login:

  claude mcp add volo-alloy -- python -m so101_recovery.volo.alloy_mcp --root outputs/volo/alloy
"""
import argparse
import json

from .alloy import LocalAlloyStore


def build(root):
    from mcp.server.fastmcp import FastMCP

    store = LocalAlloyStore(root)
    app = FastMCP("volo-alloy-standin")

    @app.tool()
    def list_mesh_tables() -> str:
        """Tables you can query: files(file_id,key,uploaded_at), file_meta(file_id,key,value,value_num),
        messages(file_id,topic,log_time,data JSON) for topics /volo/failure, /volo/step, /volo/step_summary."""
        return json.dumps(store.query("SELECT name, sql FROM sqlite_master WHERE type='table'"), indent=1)

    @app.tool()
    def query_storage(sql: str) -> str:
        """Run read-only SQL (SQLite dialect; the alloy.mesh. prefix is accepted and stripped)."""
        if not sql.lstrip().lower().startswith(("select", "with")):
            return "only SELECT/WITH queries are allowed"
        return json.dumps(store.query(sql)[:500], indent=1, default=str)

    @app.tool()
    def list_failures(failure_class: str = "", run_id: str = "") -> str:
        """VoLo failure records (episode_ref, step, failure_class, reason, route, rescue, snapshot paths)."""
        return json.dumps(store.failures(failure_class=failure_class or None, run_id=run_id or None), indent=1)

    @app.tool()
    def compare_policies(run_id: str = "") -> str:
        """Agent vs VLA per-step telemetry: success rate, duration, joint path, load, jerk."""
        return json.dumps(store.compare(run_id or None), indent=1)

    @app.tool()
    def approved_episodes() -> str:
        """Episode refs whose latest decision under so101/approved/ is 'approved'."""
        return json.dumps(store.approved_episodes())

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/volo/alloy")
    build(ap.parse_args().root).run()


if __name__ == "__main__":
    main()
