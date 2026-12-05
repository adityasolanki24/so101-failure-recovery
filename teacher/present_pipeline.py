"""Serve the judging diagram and re-execute the saved lesson on the local workstation."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import time
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from urllib.parse import urlsplit
from zipfile import ZipFile

import cv2

from live_teacher_off import summarize
from replay_live_lesson import ARCHIVE_SHA, replay
from so101_recovery.volo.teacher_off_eval import sha

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence"
LESSON = ROOT / "outputs/live-aspire-v3"


class LiveLesson:
    def __init__(self, args):
        self.args = args
        self.lock = Lock()
        self.state = {"running": False, "revision": 0, "supports_comparison": True}

    def publish(self, **values):
        with self.lock:
            self.state = {**self.state, **values, "revision": self.state["revision"]+1}

    def start(self, *, comparison=False):
        with self.lock:
            if self.state["running"]:
                return False
            self.state = {"running": True, "revision": self.state["revision"]+1, "stage": 7 if comparison else 1,
                          "title": "Opening the recorded comparison" if comparison else "Replaying the missed pick",
                          "detail": "MuJoCo is loading the recorded student commands.",
                          "payload": "Checking the pinned source recording", "comparison": comparison, "supports_comparison": True}
        Thread(target=self.run_comparison if comparison else self.run, daemon=True).start()
        return True

    @staticmethod
    def encode_views(views):
        frames = {}
        for name, rgb in views.items():
            small = cv2.resize(rgb[:, :, ::-1], (320,240), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 79])
            if not ok:
                raise RuntimeError("Camera encoding failed")
            frames[name] = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
        return frames

    def camera(self, attempt, ticks, lift, views):
        first = attempt == "attempt-1"
        self.publish(stage=2 if first else 3, title="Running the first recovery" if first else "Running the revised recovery",
                     detail="ASPIRE is executing the saved model-written program in a fresh MuJoCo scene. These images are being rendered now.",
                     payload=f"Teacher commands applied · {ticks}     Peak rise · {1000*lift:.1f} mm", frames=self.encode_views(views))

    def run_comparison(self):
        from eval_auxiliary import registered
        from eval_local_tolerance import config
        from examples.render_teacher_off import learned_frames
        from so101_recovery.volo.pick_gate import digest
        from so101_recovery.volo.teacher_off_eval import read_result

        try:
            chart = json.loads((EVIDENCE/"groot-local-tolerance.json").read_bytes())
            measured = next(row for row in chart["layouts"] if row["id"] == 50000)
            settings = config()
            with registered(settings["layouts"]):
                for arm, title in (("original", "Original GR00T"), ("v3", "Fine-tuned GR00T V3")):
                    root = ROOT/"outputs/teacher-off/groot-local-tolerance"/arm
                    run = json.loads((root/"run.json").read_bytes())
                    row = read_result(root, measured["id"], digest(run))
                    if (run["policy"]["artifact_identity"] != settings["registration"]["arms"][arm]
                            or row["mcap_sha256"] != measured[arm]["mcap_sha256"]
                            or row["initial_state_sha256"] != measured["initial_state_sha256"]):
                        raise ValueError("The trial differs from the published paired result")
                    for elapsed, views, lift in learned_frames(root/"layout-50000", row, queries_only=True):
                        self.publish(stage=7, title=title, detail="MuJoCo is replaying the recorded student commands on the same 3 mm shift. Both camera views are rendered from the simulation.",
                                     payload=f"Simulation {elapsed:.2f} s · Peak rise {1000*lift:.1f} mm · Teacher commands 0",
                                     frames=self.encode_views(views))
                        time.sleep(.45)
            original, v3 = measured["original"], measured["v3"]
            self.publish(title="Both teacher-off trials reproduced",
                         detail=f"On this start, the original lifted {1000*original['max_lift_m']:.1f} mm. V3 lifted {1000*v3['max_lift_m']:.1f} mm and held for {v3['longest_hold_s']:.1f} s. MuJoCo verified the cameras, applied controls and physics.",
                         payload=f"All 16 nearby starts · Original {chart['totals']['before']}/16 · V3 {chart['totals']['after']}/16", running=False)
        except Exception as error:
            print(f"Comparison replay stopped: {type(error).__name__}: {error}", flush=True)
            self.publish(title="Comparison replay stopped", detail="The workstation terminal identifies the failed check.",
                         payload=type(error).__name__, running=False)

    def run(self):
        try:
            if sha(self.args.archive) != ARCHIVE_SHA:
                raise ValueError("The source archive differs from its published checksum")
            with TemporaryDirectory(prefix="so101-pitch-") as tmp, ZipFile(self.args.archive) as archive:
                scratch = Path(tmp)
                for attempt in ("attempt-1", "attempt-2"):
                    stage = scratch / attempt
                    stage.mkdir()
                    revised = replay(archive, attempt, stage, progress=self.camera)
                if not revised["success"]:
                    raise ValueError("The revised recovery did not pass")
                self.publish(stage=4, title="Checking the recording in Alloy",
                             detail="A live SQL query is checking the hosted action count, camera counts, program identity and measured outcome.",
                             payload=f"MuJoCo just reproduced {1000*revised['lift_m']:.1f} mm and {revised['hold_s']:.2f} s.")
                query = subprocess.run([self.args.alloy_python, ROOT/"examples/read_lesson_evidence.py",
                                        EVIDENCE/"live-aspire-layout2-attempt2-alloy.json"],
                                       capture_output=True, text=True, check=True, timeout=75)
                counts = json.loads(query.stdout)["counts"]
                self.publish(stage=5, title="Building a fresh LeRobot episode",
                             detail="The exporter is aligning camera images, joint states and actions from the verified recording.",
                             payload=f"Alloy returned {counts['/so101/review/teacher_action']} actions and both synchronized camera streams.")
                dataset = scratch/"fresh-episode"
                subprocess.run([self.args.dataset_python, ROOT/"training/export_live_recovery.py", LESSON/"attempt-2",
                                LESSON/"approved-hold", dataset, "--aspire", ROOT/"outputs/aspire-source"],
                               capture_output=True, text=True, check=True, timeout=120)
                source = dataset/"meta/teaching_sources.json"
                training = json.loads((EVIDENCE/"groot-v5-training.json").read_bytes())["training"]
                if sha(source) != training["source_manifest_sha256"]:
                    raise ValueError("Fresh episode differs from what trained V5")
                self.publish(stage=6, title="Matching the saved A100 training receipt",
                             detail="The newly exported episode matches the data used for the earlier cloud run. The recorded training job produced the V5 checkpoint.",
                             payload=f"{training['training_episode_frames']} frames matched · {training['steps']:,} saved optimizer updates")
                v3, v5 = (summarize(arm) for arm in ("v3", "v5"))
                self.publish(stage=7, title="Teacher-off results reproduced",
                             detail="MuJoCo just replayed all six recorded trials from the same failed state and checked the cameras, commands and physical outcome.",
                             payload=f"V3 {v3['successes']}/3 · V5 {v5['successes']}/3 · 217-frame lesson matched",
                             running=False, frames=None)
        except Exception as error:
            print(f"Live presentation stopped: {type(error).__name__}: {error}", flush=True)
            self.publish(title="Live replay stopped", detail="The last completed stage is shown. The workstation terminal identifies the failed check.",
                         payload=type(error).__name__,running=False)


def serve(args):
    live = LiveLesson(args)
    page = ROOT/"docs/presentation/pipeline.html"
    local = f"127.0.0.1:{args.port}"

    class Handler(BaseHTTPRequestHandler):
        def reply(self, content, kind, code=200):
            self.send_response(code)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(len(content)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.reply(page.read_bytes(),"text/html; charset=utf-8")
            elif path == "/evidence/groot-local-tolerance-first-pick.mp4":
                self.reply((EVIDENCE/"groot-local-tolerance-first-pick.mp4").read_bytes(),"video/mp4")
            elif path == "/status":
                with live.lock:
                    body = json.dumps(live.state).encode()
                self.reply(body,"application/json")
            else:
                self.send_error(404)

        def do_POST(self):
            if (self.path not in ("/start", "/start-comparison") or self.headers.get("Host") != local
                    or self.headers.get("Origin") != "http://" + local):
                self.send_error(403)
                return
            started = live.start(comparison=self.path == "/start-comparison")
            self.reply(b"{}","application/json",202 if started else 409)

        def log_message(self, pattern, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1",args.port), Handler) as server:
        print(f"http://{local}/?live=1",flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8764)
    parser.add_argument("--archive",type=Path,default=LESSON/"publication/source.zip")
    parser.add_argument("--alloy-python",type=Path,required=True)
    parser.add_argument("--dataset-python",type=Path,required=True)
    serve(parser.parse_args())
