import base64
from collections import defaultdict
import json
import os

import cv2
import numpy as np
import pytest


@pytest.mark.skipif(os.getenv("PHYSICAL_AI_TEST_RENDER") != "1", reason="requires camera rendering")
def test_missed_grasp_mcap_matches_native_recording(tmp_path):
    reader = pytest.importorskip("mcap.reader")
    from examples.alloy_sim_pick import record

    episode = tmp_path / "offset-pick"
    result = record(episode, seed=42)
    assert result["outcome"] == "missed_grasp"
    assert result["tool_rise_m"] > .05 and abs(result["max_block_rise_m"]) < .001
    topics = defaultdict(list)
    with (episode / "alloy/offset-pick.mcap").open("rb") as stream:
        for _, channel, msg in reader.make_reader(stream, validate_crcs=True).iter_messages():
            topics[channel.topic].append((msg.log_time, json.loads(msg.data)))
    states, actions = topics["/so101/state"], topics["/so101/action"]
    images, events = topics["/so101/camera/overview"], topics["/so101/outcome"]
    with np.load(episode / "recording/trajectory.npz", allow_pickle=False) as raw:
        assert len(states) == len(actions) + 1
        assert [stamp for stamp, _ in states[:-1]] == [stamp for stamp, _ in actions]
        np.testing.assert_allclose([m["target_rad"] for _, m in actions], raw["actions"])
        np.testing.assert_allclose([m["block_xyz_m"] for _, m in states[1:]], raw["next_qpos"][:, 6:9])
        assert [t for t, _ in images] == [states[i][0] for i in raw["frame_steps"]]
    last_image = cv2.imdecode(np.frombuffer(base64.b64decode(images[-1][1]["data"]), np.uint8),
                              cv2.IMREAD_COLOR)
    assert last_image is not None and last_image.size > 0
    assert events == [(states[-1][0], result)]
    assert events[0][0] == images[-1][0]
    metadata = json.loads((episode / "alloy/metadata.json").read_text())
    assert metadata["source"] == "mujoco_simulation" and metadata["training_approved"] is False
