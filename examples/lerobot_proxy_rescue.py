"""Write one verified simulated teacher segment to a local LeRobot v3 dataset."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def export(segment, output):
    manifest = json.loads((segment / "training_metadata.json").read_text())
    if manifest["schema"] != "so101.sim_verified_rescue.v1" or manifest["source"] != "mujoco_scripted_teacher":
        raise ValueError("Expected the verified MuJoCo rescue segment")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    repo_id = "local/so101-simulated-rescue"
    with np.load(segment / "teacher.npz", allow_pickle=False) as rows, TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "episode"
        names = [f"{joint}.rad" for joint in manifest["joint_order"]]
        features = {key: {"shape": (len(names),), "names": names, "dtype": "float32"}
                    for key in ("observation.state", "action")}
        for view in ("overhead", "wrist"):
            key = f"observation.images.{view}"
            features[key] = {"shape": rows[key].shape[1:], "names": ["height", "width", "channels"], "dtype": "image"}
        count = manifest["ticks"]
        if any(len(rows[key]) != count for key in features):
            raise ValueError("Segment arrays and manifest disagree")
        writer = LeRobotDataset.create(repo_id=repo_id, root=root, fps=manifest["hz"], features=features,
                                       robot_type="so101_follower", use_videos=False)
        for i in range(count):
            writer.add_frame({**{key: rows[key][i] for key in features}, "task": manifest["instruction"]})
        writer.save_episode()
        writer.finalize()
        # Reopen the saved dataset and verify each decoded frame, action and joint position.
        saved = LeRobotDataset(repo_id, root=root)
        if len(saved) != count or saved.num_episodes != 1:
            raise ValueError("Unexpected number of saved frames or episodes")
        for i in range(count):
            sample = saved[i]
            if sample["task"] != manifest["instruction"]:
                raise ValueError("Incorrect task text")
            for key in features:
                value = sample[key].numpy()
                if ".images." in key:
                    value = np.rint(value.transpose(1, 2, 0) * 255).astype(np.uint8)
                np.testing.assert_array_equal(value, rows[key][i])
        (root / "meta" / "source_segment.json").write_text(json.dumps(manifest, indent=2) + "\n")
        del saved, writer
        root.rename(output)
    print(f"Verified one LeRobot episode with {count} observation/action pairs in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.segment, args.output)
