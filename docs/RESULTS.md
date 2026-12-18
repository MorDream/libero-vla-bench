# 结果（RESULTS）

> 待训练完成后填写。原则：只写实测数字 + CI；没跑出来的不填，不为「好看」调口径。

## 1. 主表（4 套件，10 集/任务，seed 1000）

| 策略 | 配置 | Spatial | Object | Goal | Long | 平均 | 训练 GPU·h | 峰值显存 |
|---|---|---|---|---|---|---|---|---|
| ACT | bs 16 · 260k 步 · chunk 20 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Diffusion Policy | bs 16 · 150k 步 · horizon 16 · crop 224 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| SmolVLA | bs 8 · 40–60k 步（缩小批量） | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 2. 锚任务细表（50 集/任务）

| 策略 | Object task0 成功率 (CI95) | 成功步数 | Long task0 成功率 (CI95) | 成功步数 | 延迟 ms/action |
|---|---|---|---|---|---|
| ACT | TBD | TBD | TBD | TBD | TBD |
| Diffusion Policy | TBD | TBD | TBD | TBD | TBD |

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
- [ ] 硬件口径（4090 24GB）与耗时实录
- [ ] 任何中途调参的决策记录（日期 + 原因）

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
