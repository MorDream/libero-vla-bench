# 结果（RESULTS）

> 待训练完成后填写。原则：只写实测数字 + CI；没跑出来的不填，不为「好看」调口径。

## 1. 主表（4 套件，10 集/任务，seed 1000）

| 策略 | 配置 | Spatial | Object | Goal | Long | 平均 | 训练 GPU·h | 峰值显存 |
|---|---|---|---|---|---|---|---|---|
| ACT | bs 16 · 260k 步 · chunk 20 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Diffusion Policy（100 步去噪） | **48/50 · 96.0% (86.5–98.9)** | ≈68（视频时长估算） | 未训练该任务 | — | TBD |
| Diffusion Policy（10 步去噪，加速对照） | **49/50 · 98.0% (89.5–99.6)** | TBD | 未训练该任务 | — | TBD |
| SmolVLA | bs 8 · 40–60k 步（缩小批量） | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 2. 锚任务细表（50 集/任务）

| 策略 | Object task0 成功率 (CI95) | 成功步数 | Long task0 成功率 (CI95) | 成功步数 | 延迟 ms/action |
|---|---|---|---|---|---|
| ACT | **50/50 · 100.0% (92.9–100.0)** | ≈68（视频时长估算，见下） | 未训练该任务（该 ckpt 仅 obj0 44 集） | — | TBD |
| Diffusion Policy | 训练中（150k 步，ETA 约 22:25） | TBD | TBD | TBD | TBD |

**DP · 锚任务 A（libero_object task 0，2026-12-18 实测）**

- 训练：`lerobot-train --policy.type=diffusion`，44 集，bs 16、horizon 16 / n_action_steps 8 / crop 224、150k 步、seed 1000；278M 参数。
- 耗时/显存：**3 h 00 min 42 s**（13.84 step/s，3.01 GPU·h）；峰值显存 6.8 GB；ckpt 25k→150k 每 25k 存一次（每个约 3.2 GB）。
- 评测（两档去噪步数，同 50 个初始状态 / seed 1000 / bs 5 / 256×256 / `init_states=true`）：
  - `num_inference_steps=100`（默认）：**48/50 = 96.0%（Wilson 95% CI 86.5–98.9）**，总耗时 180.4 s（3.61 s/集）；失败在初始状态序号 45、47（0 起）。
  - `num_inference_steps=10`：**49/50 = 98.0%（Wilson 95% CI 89.5–99.6）**，总耗时 105.2 s（2.11 s/集）；失败在序号 45。
  - 两档 CI 重叠，50 集样本下未显示成功率差异；10 步去噪评测耗时降约 42%。
- 成功步数：前 10 集视频时长均值 6.75 s（10 fps）→ 约 68 步。
- 与 ACT 对比：ACT 50/50（92.9–100）vs DP 48/50（86.5–98.9），**CI 重叠 → 本数据（n=50、单 seed）未显示差异**。
- 原始产物：`results/raw/dp_obj0_eval_info.json`、`dp_obj0_inf10_eval_info.json` 及对应 `*_metrics.csv`。

**ACT · 锚任务 A（libero_object task 0，2026-12-18 实测）**

- 训练：`lerobot-train --policy.type=act`，44 集 / 6,867 帧，bs 16、chunk 20 / n_action_steps 20、260k 步、seed 1000；51.56M 参数。
- 耗时/显存：**2 h 53 min 05 s**（平均 25.04 step/s，2.88 GPU·h）；峰值显存 2.5 GB（RTX 4090 24G）。
- 评测：`scripts/eval_act.sh`，`--env.task=libero_object --env.task_ids='[0]'`，`init_states=true`、256×256、seed 1000、n_episodes 50、batch 5。
- 结果：**50/50 成功，100.0%（Wilson 95% CI 92.9%–100.0%）**；50 集总耗时 83.3 s（1.67 s/集，含环境 step 与视频录制，不是纯推理延迟）。
- 成功步数：官方仅保存前 10 集 rollout 视频，时长均值 6.76 s（10 fps）→ **约 68 步**（`eval_episode_*.mp4`，范围 64–74 步）；全 50 集的步数分布需改 eval 代码另行记录。
- 原始产物：`results/raw/act_obj0_eval_info.json`、`results/raw/act_obj0_metrics.csv`。
- 对照：与社区同协议（Object task0，44 条示教）ACT 50/50 的公开量级一致。

## 3. 数据量消融（libero_object task0，seed 0 嵌套子集，50 集）

| demos | ACT | DP |
|---|---|---|
| 10 | TBD | TBD |
| 25 | TBD | TBD |
| 44 | TBD | TBD |

## 4. 子步骤成功率

（见 `subgoal_events.jsonl` 汇总表，待补）

## 5. 口径偏差与限制

- [ ] 训练 seed 数（默认 1）
- [ ] SmolVLA 批量/步数 vs 官方配方的差距说明
- [x] 硬件口径（4090 24GB）与耗时实录：ACT obj0 2 h 53 min、25.0 step/s、峰值 2.5 GB
- [x] 中途改动记录：cuDNN 9.1→pip 9.20 库前置；DP 加 `lerobot[diffusion]`；eval 用 batch 5（50 集 83 s）
- [ ] 锚任务单任务训练时，归一化 stats 仍沿用全数据集（数据集的默认行为），非单任务统计量
- [x] 成功步数：`lerobot-eval` 只保留前 10 集视频，步数均值由视频时长估算（10 fps）；失败回合（如 DP 的 45、47 位）没有视频，做失败归因前需改 eval 或单独重跑失败初始状态
- [x] DP 去噪步数对照：100 步 48/50 (86.5–98.9, 3.61 s/集) vs 10 步 49/50 (89.5–99.6, 2.11 s/集)，CI 重叠

## 6. 工程冒烟记录（非正式指标，仅证明链路通）

> 环境：`lerobot[libero,smolvla,diffusion]==0.7.0`、torch 2.13.0+cu130、torchvision 0.28.0、mujoco 3.3.7、robosuite 1.4.0、Python 3.12.16、1×RTX 4090 24G；数据 `lerobot/libero` 全量本地副本（`--dataset.root`），锚任务 `libero_object` task 0（44 集 / 6867 帧）。

| 步骤 | 配置 | 实测 | 结论 |
|---|---|---|---|
| 数据读取 | 本地 `root`，episode 8 | 1.0 s/集；`observation.images.image/image2` (3,256,256) f32、`observation.state` (8,) f32、`action` (7,) f32 | 通过（边下边读时 210 s/集） |
| 环境 reset/step | `LiberoEnvConfig(libero_object, task_ids=[0], 256×256, relative, init_states)` | obs `image/image2` (1,256,256,3) uint8、`state` (1,8) f32；5 步随机动作正常，`info` 含 `is_success/task/elapsed_steps` | 通过 |
| ACT 训练 smoke | bs 16 · 200 步 · chunk 20 / n_action_steps 20 · seed 1000 | 51.56M 参数；24 step/s，200 步约 6 s（不含加载）；峰值显存 2.4 GB；产出 `checkpoints/000200` 与 `last`（591 MB 含优化器状态） | 通过 |
| ACT 评测 smoke | 1 集 · bs 1 · seed 1000 · init_states · 256×256 | 16.5 s/集；成功率 0/1（Wilson 0–79.3%），符合 200 步欠训练的预期；写出 `eval_info.json` 与 `videos/libero_object_0/eval_episode_0.mp4` | 通过（仅链路验证，非结果） |
| DP 训练 smoke | bs 16 · 200 步 · horizon 16 / n_action_steps 8 / crop 224 · seed 1000 | 278M 参数；约 3.5 step/s，200 步约 57 s；运行中峰值显存 3.1 GB；checkpoint 3.2 GB | 通过（需 `lerobot[diffusion]`，diffusers 0.39.0） |
| SmolVLA 训练 smoke | bs 8 · 20 步 · `load_vlm_weights=true` · seed 1000 | 总 450M / 可训练 100M；约 1.95 s/step，20 步 37 s；checkpoint 1.3 GB；显存未采样 | 通过（首次加载 VLM 时对 hf-mirror 的 rate limit 需重试等待） |
| SmolVLA 评测 smoke | 1 集 · bs 1 · seed 1000 | 18.2 s/集；成功率 0/1（欠训练） | 通过（链路验证） |

- 复现命令见 `scripts/train_act.sh` / `scripts/eval_act.sh`；首次训练额外需要 `--dataset.root=<本地数据集目录>`。
