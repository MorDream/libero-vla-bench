#!/usr/bin/env python3
"""Offline (teacher-forced) evaluation of a trained ACT checkpoint on AgiBot World task_327.

Real-robot data has no closed-loop simulator, so the evaluation reports action-prediction
error on held-out episodes:

  for every anchor frame t (every `stride` frames) of each val episode:
    obs  = (3 camera images @ t, observation.state @ t)
    pred = policy.predict_action_chunk(obs)     -> (chunk_size, 22) real action space
    gt   = actions[t : t + chunk_size]
  metrics:
    - L1 / MSE at the first predicted step (k=0)
    - L1 / MSE averaged over the whole valid horizon
    - per-horizon L1 curve (k = 0..chunk-1)
    - per-dimension L1 and per-group L1 (arms / grippers / waist / head / base velocity)
    - per-skill (Pick / Place / ...) breakdown using episodes action_config annotations
    - baseline: persistence (repeat the previous GT action) for reference

Outputs JSON (and a small csv summary).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import LeRobotDataset
from lerobot.policies import make_policy, make_pre_post_processors

GROUPS = [
    ("left_arm_pos", 0, 3),
    ("right_arm_pos", 3, 6),
    ("left_arm_quat", 6, 10),
    ("right_arm_quat", 10, 14),
    ("left_gripper", 14, 15),
    ("right_gripper", 15, 16),
    ("waist", 16, 18),
    ("head", 18, 20),
    ("base_velocity", 20, 22),
]
OBS_KEYS = [
    "observation.state",
    "observation.images.head",
    "observation.images.hand_left",
    "observation.images.hand_right",
]


def load_episodes(split: str | None, episodes_json: str | None) -> list[int]:
    if episodes_json:
        p = Path(episodes_json)
        if p.exists():
            j = json.loads(p.read_text())
        else:
            j = json.loads(episodes_json)
        if isinstance(j, dict):
            j = j["episodes"] if "episodes" in j else j["val"]
        return [int(x) for x in j]
    if split:
        j = json.loads(Path(split).read_text())
        return [int(x) for x in j["val"]]
    raise SystemExit("provide --episodes-json or --split")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to .../pretrained_model")
    ap.add_argument("--repo-id", default="agibot/task_327")
    ap.add_argument("--root", default="/root/gpufree-data/datasets/agibot/task_327_v30")
    ap.add_argument("--split", default=None)
    ap.add_argument("--episodes-json", default=None)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-anchors", type=int, default=0, help="0 = all")
    ap.add_argument("--actions-json", default="/root/gpufree-data/datasets/agibot/task_327_action_config.json")
    ap.add_argument("--out", default="results/raw/agibot_act_offline_eval.json")
    args = ap.parse_args()

    val_eps = load_episodes(args.split, args.episodes_json)
    t0 = time.time()
    ds = LeRobotDataset(args.repo_id, root=args.root, episodes=val_eps)
    meta = ds.meta
    print(f"[eval] loaded {len(ds)} frames from {len(val_eps)} val episodes in {time.time()-t0:.1f}s")

    # episode index + action table (filtered dataset order)
    raw = ds.select_columns(["episode_index", "action"])
    ep_ids = np.array([int(r["episode_index"]) for r in raw], dtype=np.int64)
    acts = np.array([r["action"] for r in raw], dtype=np.float32)
    assert acts.shape[1] == 22, acts.shape
    act_std = acts.std(axis=0)
    const_dims = [int(i) for i in np.where(act_std < 1e-9)[0]]
    active = np.where(act_std >= 1e-9)[0]
    print(f"[eval] const action dims (zero variance in val): {const_dims}; active dims: {len(active)}")

    # policy
    cfg = PreTrainedConfig.from_pretrained(args.ckpt)
    cfg.pretrained_path = args.ckpt
    policy = make_policy(cfg, ds_meta=meta)
    policy.eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=args.ckpt)
    device = next(policy.parameters()).device
    chunk = int(cfg.chunk_size)

    # anchors: (ep, local_start_index, local_anchor_pos, global_index)
    ep_lens = {ep: int((ep_ids == ep).sum()) for ep in val_eps}
    anchors = []
    for ep in val_eps:
        loc = np.where(ep_ids == ep)[0]
        if len(loc) == 0:
            continue
        for pos in range(0, len(loc), args.stride):
            anchors.append((ep, int(loc[0]), pos, int(loc[pos])))
    if args.max_anchors:
        anchors = anchors[: args.max_anchors]
    print(f"[eval] {len(anchors)} anchors (stride={args.stride}, chunk={chunk})")

    skills = {}
    if args.actions_json and Path(args.actions_json).exists():
        skills = json.loads(Path(args.actions_json).read_text())

    def skill_of(ep: int, frame: int) -> str:
        for seg in skills.get(str(ep), []):
            if seg.get("start_frame", 0) <= frame < seg.get("end_frame", 10**9):
                return str(seg.get("skill", "other"))
        return "other"

    D = acts.shape[1]
    sum_abs_k0 = np.zeros(D, dtype=np.float64)
    sum_sq_k0 = np.zeros(D, dtype=np.float64)
    n_k0 = 0
    sum_abs_h = np.zeros(D, dtype=np.float64)
    sum_sq_h = np.zeros(D, dtype=np.float64)
    n_h = 0
    hor_abs = np.zeros(chunk, dtype=np.float64)
    hor_cnt = np.zeros(chunk, dtype=np.float64)
    base_abs_k0 = np.zeros(D, dtype=np.float64)
    base_abs_h = np.zeros(D, dtype=np.float64)
    base_n_k0 = 0
    base_n_h = 0
    skill_abs = {}
    skill_cnt = {}
    per_ep = {}
    t0 = time.time()

    with torch.inference_mode():
        for b0 in range(0, len(anchors), args.batch):
            batch_anchors = anchors[b0 : b0 + args.batch]
            idxs = [a[3] for a in batch_anchors]
            items = ds.__getitems__(idxs)
            batch = {}
            for k in OBS_KEYS:
                vals = [torch.as_tensor(it[k]) for it in items]
                batch[k] = torch.stack(vals)
            batch = pre(batch)
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            pred = policy.predict_action_chunk(batch)  # (B, chunk, D) normalized
            B, T, Dd = pred.shape
            pred = post(pred.reshape(B * T, Dd)).reshape(B, T, Dd).float().cpu().numpy()

            for bi, (ep, ep_start, pos, gidx) in enumerate(batch_anchors):
                valid = min(T, ep_lens[ep] - pos)
                gt = acts[ep_start + pos : ep_start + pos + valid]  # (valid, D)
                pr = pred[bi, :valid]
                err = np.abs(pr - gt)
                mix = (gt - pr) ** 2

                sum_abs_k0 += err[0]
                sum_sq_k0 += mix[0]
                n_k0 += 1
                sum_abs_h += err.mean(axis=0)
                sum_sq_h += mix.mean(axis=0)
                n_h += 1
                hor_abs[:valid] += err.mean(axis=1)
                hor_cnt[:valid] += 1

                sk = skill_of(ep, pos)
                skill_abs.setdefault(sk, np.zeros(D, dtype=np.float64))
                skill_abs[sk] += err.mean(axis=0)
                skill_cnt[sk] = skill_cnt.get(sk, 0) + 1

                pe = per_ep.setdefault(str(ep), {"n": 0, "l1_k0": 0.0, "l1_h": 0.0})
                pe["n"] += 1
                pe["l1_k0"] += float(err[0].mean())
                pe["l1_h"] += float(err.mean())

                if pos > 0:
                    prev = acts[ep_start + pos - 1]
                    base_abs_k0 += np.abs(prev - gt[0])
                    base_abs_h += np.abs(prev[None, :] - gt).mean(axis=0)
                    base_n_k0 += 1
                    base_n_h += 1
            if (b0 // args.batch) % 20 == 0:
                print(f"[eval] {b0 + len(batch_anchors)}/{len(anchors)} anchors, {time.time()-t0:.0f}s", flush=True)

    eps_t = time.time() - t0
    res = {
        "checkpoint": args.ckpt,
        "n_val_episodes": len(val_eps),
        "n_anchors": int(n_k0),
        "stride": args.stride,
        "chunk_size": chunk,
        "eval_time_s": round(eps_t, 1),
        "overall": {
            "l1_k0": float(sum_abs_k0.mean() / n_k0),
            "mse_k0": float(sum_sq_k0.mean() / n_k0),
            "l1_horizon": float(sum_abs_h.mean() / n_h),
            "mse_horizon": float(sum_sq_h.mean() / n_h),
        },
        "const_action_dims": const_dims,
        "active_action_dims": [int(i) for i in active],
        "overall_active": {
            "l1_k0": float(sum_abs_k0[active].mean() / n_k0),
            "mse_k0": float(sum_sq_k0[active].mean() / n_k0),
            "l1_horizon": float(sum_abs_h[active].mean() / n_h),
            "mse_horizon": float(sum_sq_h[active].mean() / n_h),
        },
        "baseline_persistence": {
            "n": int(base_n_k0),
            "l1_k0": float(base_abs_k0.mean() / max(base_n_k0, 1)),
            "l1_horizon": float(base_abs_h.mean() / max(base_n_h, 1)),
        },
        "per_dim_l1_k0": (sum_abs_k0 / max(n_k0, 1)).round(6).tolist(),
        "per_dim_l1_horizon": (sum_abs_h / max(n_h, 1)).round(6).tolist(),
        "per_dim_mse_k0": (sum_sq_k0 / max(n_k0, 1)).round(6).tolist(),
        "per_horizon_l1": (hor_abs / np.maximum(hor_cnt, 1)).round(6).tolist(),
        "groups": {
            name: {
                "l1_k0": float(sum_abs_k0[a:b].mean() / n_k0),
                "l1_horizon": float(sum_abs_h[a:b].mean() / n_h),
            }
            for name, a, b in GROUPS
        },
        "per_skill_l1_horizon": {
            k: {"n": int(skill_cnt[k]), "l1": float(skill_abs[k].mean() / skill_cnt[k])}
            for k in sorted(skill_abs)
        },
        "per_episode": {
            k: {"n": v["n"], "l1_k0": v["l1_k0"] / v["n"], "l1_horizon": v["l1_h"] / v["n"]}
            for k, v in sorted(per_ep.items(), key=lambda x: int(x[0]))
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("overall", "overall_active", "const_action_dims", "baseline_persistence", "n_anchors", "eval_time_s")}, indent=2))
    print("groups:", json.dumps(res["groups"], indent=1))
    print("saved ->", out)


if __name__ == "__main__":
    main()
