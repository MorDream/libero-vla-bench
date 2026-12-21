# libero-vla-bench

在**单张 RTX 4090（24GB）**上复现三类机器人操作策略 —— ACT、Diffusion Policy、SmolVLA —— 并在 LIBERO 四个套件上以**统一口径**（同初始状态、同 seed、Wilson 95% 置信区间）评测；另含 **10 / 25 / 44 条示教的数据量消融** 与 **失败归因**。

> 状态：锚任务（LIBERO-Object task 0）ACT / Diffusion Policy / SmolVLA 与 10/25/44 条示教消融已完成（`docs/RESULTS.md` §2–§3）；AgiBot World Beta task_327 的 ACT 跨数据集复现见 [`docs/AGIBOT.md`](docs/AGIBOT.md)（离线留出评测，训练中）。四套件全量主表尚未跑，主表仍为 TBD。先读 [`docs/BACKGROUND.md`](docs/BACKGROUND.md)（模型 / 数据格式 / 指标背景），计划见 [`docs/PLAN.md`](docs/PLAN.md)，评测口径见 [`docs/PROTOCOL.md`](docs/PROTOCOL.md)。

## 结果（待填）

| 策略 | 规模 / 训练配置 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-Long | 平均 |
|---|---|---|---|---|---|---|
| ACT（chunk 20） | 4090 · bs 16 · 260k steps | TBD | TBD | TBD | TBD | TBD |
| Diffusion Policy（horizon 16） | 4090 · bs 16 · 150k steps | TBD | TBD | TBD | TBD | TBD |
| SmolVLA（450M，缩小批量） | 4090 · bs 8 · 40–60k steps | TBD | TBD | TBD | TBD | TBD |
| *参考：OpenVLA-OFT（7.5B，仅推理）* | *可选加餐* | — | — | — | — | — |

每个数字附 Wilson 95% CI；主表口径与限制见 `docs/RESULTS.md`。

## 仓库结构

```
├─ docs/      BACKGROUND.md（背景知识）· PLAN.md（落地手册）· PROTOCOL.md（评测口径）· RESULTS.md · FAILURES.md
├─ scripts/   env_setup.sh · list_task_episodes.py · train_*.sh · eval_*.sh · aggregate.py · subgoal_predicates.py
├─ configs/   runs.yaml（计划运行矩阵）
├─ results/   raw/（汇总 CSV / JSON）· figures/
├─ data/      gitignored
└─ outputs/   gitignored
```

## 快速开始

```bash
# 1) 环境（conda env: libero；LeRobot 固定 tag，见脚本顶部变量）
bash scripts/env_setup.sh

# 2) 挑出锚任务的 episode 列表（写进 results/raw/；用任务文本匹配，不要用 --task-id 0）
python scripts/list_task_episodes.py \
  --task "pick up the alphabet soup and place it in the basket" \
  --out results/raw/episodes_obj0.json          # 44 条，dataset 全局 task_index=24
python scripts/list_task_episodes.py \
  --task "put both the alphabet soup and the tomato sauce in the basket" \
  --out results/raw/episodes_long0.json         # 33 条，dataset 全局 task_index=5

# 3) 训练 / 评测（示例：ACT，libero_object task 0）
EPISODES='[<上一步输出的 episode 列表>]' bash scripts/train_act.sh
POLICY_PATH=outputs/train/act_obj0/checkpoints/last/pretrained_model bash scripts/eval_act.sh

# 4) 汇总
python scripts/aggregate.py --eval-root outputs/eval --out results/raw/summary.csv
```

数据集：`lerobot/libero`（1.9GB，1693 集，4 套件 × 10 任务，8 维 state / 7 维 action，2×256×256 相机）。
本仓库所有训练命令以 LeRobot 官方 CLI 为准；不同小版本的参数名可能变化，动手前先 `lerobot-train --help` / `lerobot-eval --help` 核对。

## AgiBot World（跨数据集 · ACT）

真实机器人数据（AgiBot World Beta `task_327`，209 集 / 257,260 帧 / 30 fps；3 路 224×224 相机；state 20 维 / action 22 维）上的 ACT 复现：数据获取、字段重组、v2.1→v3.0 转换、179/30 划分与**离线留出集评测**（动作预测 L1/MSE，无仿真闭环）协议见 [`docs/AGIBOT.md`](docs/AGIBOT.md)。

```bash
bash scripts/build_agibot_dataset.sh              # 原始 v2.1 -> 重组 -> v3.0（原始文件按 docs/AGIBOT.md §2 解出）
python scripts/make_agibot_split.py               # seed 0：179 train / 30 val
EPISODES='[...]' bash scripts/train_act_agibot.sh # 100k steps, chunk 50 / n_action 25, bs 16, 3 cams 224
python scripts/eval_agibot_offline.py --ckpt outputs/train/act_agibot_task327/checkpoints/last/pretrained_model
```

## 口径要点（先看这个再看数字）

- 评测：`--env.init_states=true` + 固定 seed + 显式 `--env.observation_height=256 --env.observation_width=256`；同套件内策略共享同一批初始状态。
- SmolVLA 在 4090 上是**缩小批量复现**（官方 bs 64 × 100k 步 → 本仓库 bs 8–16 × 40–60k 步），数字不可与论文直接对比。
- 消融为**单种子 + 50 集**口径，CI 较宽，只作趋势不作显著性结论。
- 子步骤成功率为自写 predicate 的启发式近似（LIBERO 原生只给最终成功）。完整定义与限制见 `docs/PROTOCOL.md`。

## 参考

- LeRobot: https://github.com/huggingface/lerobot
- LIBERO: https://github.com/Lifelong-Robot-Learning/LIBERO
- SmolVLA: https://huggingface.co/blog/smolvla
- Diffusion Policy: https://github.com/real-stanford/diffusion_policy
- ACT: https://github.com/tonyzhaozh/act
- OpenVLA-OFT: https://github.com/moojink/openvla-oft

## License

MIT
