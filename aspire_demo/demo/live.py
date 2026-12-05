"""Local live observer: native MuJoCo window and a Tk code/camera panel.

Physics stays in the worker thread. Tk owns the main thread. The native viewer
receives its own model/data copy, so GUI controls cannot affect evaluation.
"""

import copy
import json
import queue
import re
import threading
import time

from PIL import Image


def partial_json_field(text, field):
    """Decode a string field from an incomplete streamed JSON object."""
    match = re.search(r'(?<!\\)"' + re.escape(field) + r'"\s*:\s*"', text)
    if not match:
        return ""
    output, i = [], match.end()
    escapes = {
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "b": "\b",
        "f": "\f",
        '"': '"',
        "\\": "\\",
        "/": "/",
    }
    while i < len(text):
        char = text[i]
        if char == '"':
            break
        if char == "\\":
            i += 1
            if i >= len(text):
                break
            if text[i] == "u":
                if i + 4 >= len(text):
                    break
                try:
                    output.append(chr(int(text[i + 1 : i + 5], 16)))
                except ValueError:
                    break
                i += 5
                continue
            output.append(escapes.get(text[i], text[i]))
        else:
            output.append(char)
        i += 1
    return "".join(output)


class LiveSession:
    def __init__(self, speed=1.0):
        self.speed = speed
        self.events = queue.Queue(maxsize=512)
        self.stop = threading.Event()
        self.done = threading.Event()
        self.frames_lock = threading.Lock()
        self.frames = None
        self.viewer = None
        self.view_model = None
        self.view_data = None
        self.result = None
        self._next_view = self._next_images = 0.0

    def emit(self, kind, **data):
        if self.stop.is_set():
            raise KeyboardInterrupt
        item = {"kind": kind, **data}
        try:
            self.events.put_nowait(item)
        except queue.Full:
            self.events.get_nowait()
            self.events.put_nowait(item)

    def bind(self, world):
        import mujoco as mj
        import mujoco.viewer

        if self.stop.is_set():
            raise KeyboardInterrupt
        signature = lambda m: (m.nq, m.nv, m.nbody, m.ngeom, m.ncam)
        if self.view_model is not None and signature(self.view_model) != signature(
            world.model
        ):
            self.viewer.close()
            self.viewer = None
        if self.viewer is None:
            self.view_model = copy.copy(world.model)
            self.view_data = mj.MjData(self.view_model)
            self.viewer = mujoco.viewer.launch_passive(
                self.view_model, self.view_data, show_left_ui=False, show_right_ui=False
            )
            with self.viewer.lock():
                self.viewer.cam.lookat[:] = [0.20, 0, 0.06]
                self.viewer.cam.distance = 0.65
                self.viewer.cam.azimuth = 140
                self.viewer.cam.elevation = -35
                self.viewer.opt.geomgroup[3:] = 0
                self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_JOINT] = False
                self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_INERTIA] = False
        with self.viewer.lock():
            # Only mutable scene transforms vary between these official-model snapshots.
            for name in [
                "body_pos",
                "body_quat",
                "cam_pos",
                "cam_quat",
                "cam_fovy",
                "geom_rgba",
            ]:
                getattr(self.view_model, name)[:] = getattr(world.model, name)
        self._wall_anchor = time.monotonic()
        self._sim_anchor = float(world.data.time)
        self._next_view = self._next_images = 0.0
        self.update(world, force=True)

    def tick(self, world):
        if self.stop.is_set():
            raise KeyboardInterrupt
        target = self._wall_anchor + (world.data.time - self._sim_anchor) / self.speed
        remaining = target - time.monotonic()
        if remaining > 0 and self.stop.wait(min(remaining, 0.03)):
            raise KeyboardInterrupt
        self.update(world)

    def update(self, world, force=False):
        import mujoco as mj
        from env.world import STATE

        now = time.monotonic()
        if (
            self.viewer is not None
            and self.viewer.is_running()
            and (force or now >= self._next_view)
        ):
            with self.viewer.lock():
                mj.mj_setState(
                    self.view_model, self.view_data, world.integration_state(), STATE
                )
                mj.mj_forward(self.view_model, self.view_data)
            self.viewer.sync()
            self._next_view = now + 0.04
        if force or now >= self._next_images:
            images = {c: world.render(c) for c in ["top", "wrist"]}
            with self.frames_lock:
                self.frames = (images, world.robot_state())
            self._next_images = time.monotonic() + 0.12

    def close(self):
        self.stop.set()
        if self.viewer is not None:
            self.viewer.close()


class Dashboard:
    def __init__(self, session, task):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.session = tk, session
        self.root = tk.Tk()
        self.root.title("SO-101 · Live agent and cameras")
        width, height = 1040, min(850, self.root.winfo_screenheight() - 90)
        self.root.geometry(
            f"{width}x{height}+{max(20, self.root.winfo_screenwidth() - width - 25)}+40"
        )
        self.root.minsize(850, 650)
        self.root.configure(bg="#10151d")
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#10151d")
        style.configure(
            "TLabel", background="#10151d", foreground="#dbe5ee", font=("Sans", 10)
        )
        style.configure("TNotebook", background="#10151d", borderwidth=0)
        style.configure(
            "TNotebook.Tab", background="#263342", foreground="#dbe5ee", padding=(12, 7)
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#314858"), ("active", "#263342")],
            foreground=[("selected", "#ffffff"), ("!selected", "#c0d0de")],
        )
        style.configure(
            "TButton", background="#263746", foreground="#e8f0f7", padding=(12, 7)
        )
        style.map("TButton", background=[("active", "#355467")])
        self.phase = tk.StringVar(value="Preparing simulation…")
        self.activity = tk.StringVar(value="Code will appear as the API generates it.")
        self.telemetry = tk.StringVar(value="Waiting for cameras…")
        header = ttk.Frame(self.root, padding=(16, 14))
        header.pack(fill="x")
        ttk.Label(
            header, text="SO-101 / LIVE RECOVERY", font=("Sans", 15, "bold")
        ).pack(anchor="w")
        ttk.Label(header, text=task, wraplength=850).pack(anchor="w", pady=(5, 8))
        ttk.Label(
            header, textvariable=self.phase, foreground="#72d8c3", wraplength=950
        ).pack(anchor="w")
        body = ttk.Frame(self.root, padding=(16, 0))
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True, padx=(0, 14))
        right = ttk.Frame(body, width=320)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        ttk.Label(left, textvariable=self.activity, wraplength=600).pack(
            anchor="w", pady=(0, 6)
        )
        tabs = ttk.Notebook(left)
        tabs.pack(fill="both", expand=True)
        codeframe = ttk.Frame(tabs)
        rawframe = ttk.Frame(tabs)
        tabs.add(codeframe, text="Python code")
        tabs.add(rawframe, text="API response")
        self.code = self.text_widget(codeframe, wrap="none", height=20)
        self.raw = self.text_widget(rawframe, height=20)
        self.code.tag_configure("active", background="#19594f", foreground="#ffffff")
        ttk.Label(
            left, text="Generated diagnosis / result", font=("Sans", 10, "bold")
        ).pack(anchor="w", pady=(10, 4))
        self.diagnosis = self.text_widget(left, height=5, wrap="word")
        ttk.Label(left, text="Activity", font=("Sans", 10, "bold")).pack(
            anchor="w", pady=(10, 4)
        )
        self.log = self.text_widget(left, height=7)
        self.camera_labels = {}
        self.photos = {}
        for camera, label in [
            ("top", "TOP · Overhead camera"),
            ("wrist", "WRIST · Wrist camera"),
        ]:
            ttk.Label(right, text=label, font=("Sans", 10, "bold")).pack(
                anchor="w", pady=(0, 5)
            )
            widget = tk.Label(
                right,
                bg="#182330",
                fg="#7f97a9",
                text="Waiting for image",
                width=40,
                height=12,
            )
            widget.pack(fill="x", pady=(0, 12))
            self.camera_labels[camera] = widget
        ttk.Label(right, textvariable=self.telemetry, wraplength=310).pack(
            anchor="w", pady=4
        )
        ttk.Label(
            right,
            text="MuJoCo 3D: drag to rotate and scroll to zoom.\n\nViewer controls do not affect physical evaluation.",
            wraplength=310,
            foreground="#91a5b6",
        ).pack(anchor="w", pady=12)
        footer = ttk.Frame(self.root, padding=(16, 10))
        footer.pack(fill="x")
        self.button = ttk.Button(
            footer, text="Stop execution", command=self.request_close
        )
        self.button.pack(side="right")
        ttk.Label(
            footer,
            text="Actual code and tool calls · playback at " + str(session.speed) + "×",
        ).pack(side="left")
        self.root.protocol("WM_DELETE_WINDOW", self.request_close)
        self.root.after(40, self.poll)
        self._last_frames = None

    def text_widget(self, parent, **options):
        from tkinter import ttk

        container = ttk.Frame(parent)
        container.pack(fill="both", expand=True)
        container.rowconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)
        widget = self.tk.Text(
            container,
            bg="#151e29",
            fg="#d9e5ef",
            insertbackground="#d9e5ef",
            font=("DejaVu Sans Mono", 10),
            relief="flat",
            padx=10,
            pady=8,
            **options,
        )
        widget.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(container, orient="vertical", command=widget.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        widget.configure(yscrollcommand=vertical.set)
        if options.get("wrap") == "none":
            horizontal = ttk.Scrollbar(
                container, orient="horizontal", command=widget.xview
            )
            horizontal.grid(row=1, column=0, sticky="ew")
            widget.configure(xscrollcommand=horizontal.set)
        widget.configure(state="disabled")
        return widget

    def replace(self, widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def request_close(self):
        if self.session.done.is_set():
            self.session.close()
            self.root.destroy()
        else:
            self.session.stop.set()
            self.phase.set("Stopping and preserving logs…")
            self.button.configure(state="disabled")

    def poll(self):
        from PIL import ImageTk

        try:
            for _ in range(100):
                item = self.session.events.get_nowait()
                self.handle(item)
        except queue.Empty:
            pass
        with self.session.frames_lock:
            packet = self.session.frames
        if packet is not None and packet is not self._last_frames:
            images, state = packet
            self._last_frames = packet
            for camera, array in images.items():
                photo = ImageTk.PhotoImage(
                    Image.fromarray(array).resize((320, 240)), master=self.root
                )
                self.photos[camera] = photo
                self.camera_labels[camera].configure(
                    image=photo, text="", width=320, height=240
                )
            self.telemetry.set(
                f"t = {state['sim_time']:.2f} s\nGripper: {state['gripper_opening']:.2f}\nEE: "
                + ", ".join(f"{v:.3f}" for v in state["ee_xyz_base_m"])
            )
        if self.session.done.is_set():
            self.button.configure(text="Close windows", state="normal")
            if self.session.stop.is_set():
                self.session.close()
                self.root.destroy()
                return
        self.root.after(40, self.poll)

    def handle(self, item):
        kind = item["kind"]
        if kind == "phase":
            self.phase.set(item["text"])
            self.append_log(item["text"])
        elif kind == "generation":
            self.phase.set(
                f"Generating program · attempt {item['attempt']} · {item['model']}"
            )
            self.activity.set("Receiving actual tokens from the API…")
            self.replace(
                self.code, "# Waiting for the code field in the JSON response…"
            )
            self.replace(self.raw, "")
            self.replace(self.diagnosis, "")
        elif kind == "stream":
            self.replace(self.raw, item["text"])
            code = partial_json_field(item["text"], "code")
            diagnosis = partial_json_field(item["text"], "diagnosis")
            if code:
                self.replace(self.code, code)
            if diagnosis:
                self.replace(self.diagnosis, diagnosis)
        elif kind == "policy":
            self.replace(self.code, item["code"])
            self.replace(self.diagnosis, item.get("diagnosis", ""))
            self.activity.set(item.get("label", "Program ready"))
        elif kind == "executing":
            line = item.get("line")
            self.code.tag_remove("active", "1.0", "end")
            if isinstance(line, int):
                self.code.tag_add("active", f"{line}.0", f"{line}.end+1c")
                self.code.see(f"{line}.0")
            arguments = [repr(value) for value in item["args"]]
            arguments += [
                f"{key}={value!r}" for key, value in item.get("kwargs", {}).items()
            ]
            text = f"Line {line}: {item['tool']}(" + ", ".join(arguments) + ")"
            self.activity.set(text)
            self.append_log(text)
        elif kind == "result":
            text = (
                ("PHYSICAL SUCCESS" if item["success"] else "PHYSICAL FAILURE")
                + " · "
                + item["label"]
            )
            self.phase.set(text)
            self.append_log(text)
        elif kind == "complete":
            summary = item["summary"]
            text = "Finished: " + summary["status"]
            replays = summary.get(
                "skill_new_states", summary.get("new_states_manual_primitive_tests", [])
            )
            if replays:
                text += f" · new states: {sum(x['success'] for x in replays)}/{len(replays)}"
            self.phase.set(text)
            self.append_log(text)
            if summary.get("error"):
                self.append_log(summary["error"])
            self.append_log("Evidence: " + summary["run_dir"])


def run_live(args, run_function):
    session = LiveSession(speed=args.speed)
    dashboard = Dashboard(session, args.task)

    def worker():
        try:
            session.result = run_function(args, live=session)
            session.emit("complete", summary=session.result[0])
        except KeyboardInterrupt:
            if session.result is None:
                session.result = (
                    {
                        "status": "interrupted",
                        "aspire_success": False,
                        "run_dir": args.output,
                    },
                    130,
                )
        except Exception as error:
            summary = {
                "status": "live_runtime_blocked",
                "error": f"{type(error).__name__}: {error}",
                "aspire_success": False,
                "run_dir": args.output,
            }
            session.result = (summary, 3)
            if not session.stop.is_set():
                session.emit("complete", summary=summary)
        finally:
            session.done.set()

    thread = threading.Thread(target=worker, name="so101-simulation", daemon=True)
    dashboard.root.after(150, thread.start)
    try:
        dashboard.root.mainloop()
    finally:
        session.close()
        thread.join(timeout=2)
    return session.result or (
        {"status": "interrupted", "aspire_success": False, "run_dir": args.output},
        130,
    )
