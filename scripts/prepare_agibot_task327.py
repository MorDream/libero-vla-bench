#!/usr/bin/env python3
"""Rebuild AgiBot World Beta task_327 raw LeRobot v2.1 dataset into a clean LeRobot v2.1 layout
that can be fed to `lerobot/scripts/convert_dataset_v21_to_v30.py` and trained with ACT.

Input : <src>/task_327  (raw v2.1 from ModelScope amap_cvlab/AgiBotWorld-Beta_Lerobot_v2)
Output: <dst>          (rebuilt v2.1 with standard features)

Feature layout (fixed, documented):
  observation.state (20):
      [0:3]   left  end-effector position   (observation.states.end.position[0])
      [3:6]   right end-effector position   (observation.states.end.position[1])
      [6:10]  left  end-effector quaternion (observation.states.end.orientation[0], wxyz as stored)
      [10:14] right end-effector quaternion (observation.states.end.orientation[1])
      [14]    left  gripper                 (observation.states.effector.position[0])
      [15]    right gripper                 (observation.states.effector.position[1])
      [16:18] waist                         (observation.states.waist.position)
      [18:20] head                          (observation.states.head.position)
  action (22):
      [0:3]   left  eef position            (actions.end.position[0])
      [3:6]   right eef position            (actions.end.position[1])
      [6:10]  left  eef quaternion          (actions.end.orientation[0])
      [10:14] right eef quaternion          (actions.end.orientation[1])
      [14]    left  gripper                 (actions.effector.position[0])
      [15]    right gripper                 (actions.effector.position[1])
      [16:18] waist                         (actions.waist.position)
      [18:20] head                          (actions.head.position)
      [20:22] base velocity                 (actions.robot.velocity)
  cameras (224x224 h264):
      observation.images.head       <- observation.images.head_compress
      observation.images.hand_left  <- observation.images.hand_left_compress
      observation.images.hand_right <- observation.images.hand_right_compress
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/root/gpufree-data/datasets/agibot/task_327_raw/task_327")
DST = Path(sys.argv[2] if len(sys.argv) > 2 else "/root/gpufree-data/datasets/agibot/task_327_v21")

CAMERAS = [
    ("observation.images.head", "observation.images.head_compress"),
    ("observation.images.hand_left", "observation.images.hand_left_compress"),
    ("observation.images.hand_right", "observation.images.hand_right_compress"),
]

STATE_SRC = [
    ("observation.states.end.position", 6),
    ("observation.states.end.orientation", 8),
    ("observation.states.effector.position", 2),
    ("observation.states.waist.position", 2),
    ("observation.states.head.position", 2),
]
ACTION_SRC = [
    ("actions.end.position", 6),
    ("actions.end.orientation", 8),
    ("actions.effector.position", 2),
    ("actions.waist.position", 2),
    ("actions.head.position", 2),
    ("actions.robot.velocity", 2),
]


def dense(t: pa.Table, name: str, width: int) -> np.ndarray:
    n = t.num_rows
    a = np.asarray(t[name].to_pylist(), dtype=np.float32)
    return a.reshape(n, width)


def stats_of(a: np.ndarray) -> dict:
    return {
        "min": a.min(axis=0).astype(np.float64).tolist(),
        "max": a.max(axis=0).astype(np.float64).tolist(),
        "mean": a.mean(axis=0, dtype=np.float64).tolist(),
        "std": a.std(axis=0, dtype=np.float64).tolist(),
        "count": [int(a.shape[0])],
    }


def main() -> None:
    for sub in ("meta", "data/chunk-000", "videos/chunk-000"):
        (DST / sub).mkdir(parents=True, exist_ok=True)

    raw_eps = [json.loads(line) for line in open(SRC / "meta/episodes.jsonl") if line.strip()]
    eps = sorted(e["episode_index"] for e in raw_eps)
    raw_stats = {}
    for line in open(SRC / "meta/episodes_stats.jsonl"):
        if line.strip():
            j = json.loads(line)
            raw_stats[j["episode_index"]] = j["stats"]

    print(f"[prepare] {len(eps)} episodes from {SRC} -> {DST}")

    # ---- meta/tasks.jsonl (copy) ----
    (DST / "meta/tasks.jsonl").write_text((SRC / "meta/tasks.jsonl").read_text())

    # ---- meta/info.json ----
    info = json.loads((SRC / "meta/info.json").read_text())
    raw_feats = info["features"]
    new_feats: dict = {}
    for new_key, old_key in CAMERAS:
        new_feats[new_key] = raw_feats[old_key]
    new_feats["observation.state"] = {"dtype": "float32", "shape": [20], "names": None}
    new_feats["action"] = {"dtype": "float32", "shape": [22], "names": None}
    for k in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        new_feats[k] = raw_feats[k]
    info["features"] = new_feats
    info["total_videos"] = len(CAMERAS) * info["total_episodes"]
    info["total_chunks"] = 1
    info["splits"] = {"train": f"0:{info['total_episodes']}"}
    (DST / "meta/info.json").write_text(json.dumps(info, indent=4))

    # ---- data + episodes_stats ----
    out_eps_lines = []
    out_stats_lines = []
    action_config = {}
    for e in sorted(raw_eps, key=lambda x: x["episode_index"]):
        ep = e["episode_index"]
        p = SRC / f"data/chunk-000/episode_{ep:06d}.parquet"
        t = pq.read_table(p)
        n = t.num_rows
        state = np.concatenate([dense(t, k, w) for k, w in STATE_SRC], axis=1)
        action = np.concatenate([dense(t, k, w) for k, w in ACTION_SRC], axis=1)
        assert state.shape[1] == 20 and action.shape[1] == 22, (state.shape, action.shape)

        out = pa.table({
            "observation.state": pa.FixedSizeListArray.from_arrays(
                pa.array(state.reshape(-1), type=pa.float32()), 20
            ),
            "action": pa.FixedSizeListArray.from_arrays(
                pa.array(action.reshape(-1), type=pa.float32()), 22
            ),
            "timestamp": t["timestamp"],
            "frame_index": t["frame_index"],
            "episode_index": t["episode_index"],
            "index": t["index"],
            "task_index": t["task_index"],
        })
        pq.write_table(out, DST / f"data/chunk-000/episode_{ep:06d}.parquet")

        st = {
            "observation.state": stats_of(state),
            "action": stats_of(action),
            "timestamp": stats_of(np.asarray(t["timestamp"]).reshape(n, 1)),
            "frame_index": stats_of(np.asarray(t["frame_index"]).reshape(n, 1).astype(np.float64)),
            "episode_index": stats_of(np.asarray(t["episode_index"]).reshape(n, 1).astype(np.float64)),
            "index": stats_of(np.asarray(t["index"]).reshape(n, 1).astype(np.float64)),
            "task_index": stats_of(np.asarray(t["task_index"]).reshape(n, 1).astype(np.float64)),
        }
        for new_key, old_key in CAMERAS:
            base_key = old_key.replace("_compress", "")
            if old_key in raw_stats[ep]:
                st[new_key] = raw_stats[ep][old_key]
            elif base_key in raw_stats[ep]:
                # same camera stream, stats were only computed for the full-res key in the source file
                st[new_key] = raw_stats[ep][base_key]
            else:
                st[new_key] = {
                    "min": [[[0.0]], [[0.0]], [[0.0]]],
                    "max": [[[1.0]], [[1.0]], [[1.0]]],
                    "mean": [[[0.5]], [[0.5]], [[0.5]]],
                    "std": [[[0.25]], [[0.25]], [[0.25]]],
                    "count": [int(e["length"])],
                }

        out_eps_lines.append(json.dumps({
            "episode_index": ep,
            "tasks": e["tasks"],
            "length": int(e["length"]),
        }))
        out_stats_lines.append(json.dumps({"episode_index": ep, "stats": st}))
        action_config[str(ep)] = e.get("action_config", [])

    (DST / "meta/episodes.jsonl").write_text("\n".join(out_eps_lines) + "\n")
    (DST / "meta/episodes_stats.jsonl").write_text("\n".join(out_stats_lines) + "\n")
    (DST.parent / "task_327_action_config.json").write_text(json.dumps(action_config))
    print("[prepare] wrote data + meta (episodes.jsonl, episodes_stats.jsonl, info.json)")

    # ---- videos: hardlink *_compress mp4 -> camera keys ----
    total = 0
    for new_key, old_key in CAMERAS:
        sdir = SRC / f"videos/chunk-000/{old_key}"
        ddir = DST / f"videos/chunk-000/{new_key}"
        ddir.mkdir(parents=True, exist_ok=True)
        files = sorted(sdir.glob("episode_*.mp4"))
        for f in files:
            target = ddir / f.name
            if target.exists():
                target.unlink()
            os.link(f, target)
        total += len(files)
        print(f"[prepare] videos {new_key}: {len(files)} hardlinked")
    print(f"[prepare] done, {total} videos")


if __name__ == "__main__":
    main()
