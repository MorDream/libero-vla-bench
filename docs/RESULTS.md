# 结果（RESULTS）

> 待训练完成后填写。原则：只写实测数字 + CI；没跑出来的不填，不为「好看」调口径。

## 1. 主表（4 套件，10 集/任务，seed 1000）

> 4 套件 × 40 任务的全量主表尚未开跑（当前只完成了锚任务 A = `libero_object` task 0）。先把锚任务三策略结果填在 §2，正式全量跑完后回填此表。

| 策略 | 配置 | Spatial | Object | Goal | Long | 平均 | 训练 GPU·h | 峰值显存 |
|---|---|---|---|---|---|---|---|---|
| ACT | bs 16 · 260k 步 · chunk 20 / n_action 20 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Diffusion Policy | bs 16 · 150k 步 · horizon 16 / n_action 8 / crop 224 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| SmolVLA | bs 8 · 20k 步（缩小批量） · chunk 50 / n_action 10 | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 2. 锚任务细表（50 集/任务，同 50 个初始状态 / seed 1000 / bs 5(ACT,DP) · bs 1(SmolVLA)）

| 策略 | Object task0 成功率 (CI95) | 成功步数 | Long task0 成功率 (CI95) | 成功步数 | 评测耗时 (50 集) |
|---|---|---|---|---|---|
| ACT | **50/50 · 100.0% (92.9–100.0)** | ≈68（视频时长估算） | 未训练该任务 | — | 83.3 s（1.67 s/集） |
| Diffusion Policy · 100 步去噪 | **48/50 · 96.0% (86.5–98.9)** | ≈68（视频时长估算） | 未训练该任务 | — | 180.4 s（3.61 s/集） |
| Diffusion Policy · 10 步去噪 | **49/50 · 98.0% (89.5–99.6)** | 未采样（同 ckpt，≈68） | 未训练该任务 | — | 105.2 s（2.11 s/集） |
| SmolVLA · 20k 步 | **46/50 · 92.0% (81.2–96.8)** | ≈72（视频时长估算，7.2 s） | 未训练该任务 | — | 473.6 s（9.47 s/集） |

**SmolVLA · 锚任务 A（libero_object task 0，2026-12-20 实测）**

- 训练：`lerobot-train --policy.type=smolvla`，44 集，bs 8、chunk_size 50 / n_action_steps 10、**20,000 步**、save_freq 5000、seed 1000、`load_vlm_weights=true`、`freeze_vision_encoder=true`；参数 450M（可训练约 100M）。
- 耗时/显存：**45 min 34 s**（7.31 step/s，0.56 GPU·h）；峰值显存 3.2 GB；ckpt 5k / 10k / 15k / 20k + last。
- 评测：`scripts/eval_smolvla.sh`（`TASK_IDS='[0]'`、`libero_object`、50 集、batch 1、seed 1000、`init_states=true`、256×256）。
- 结果：**46/50 = 92.0%（Wilson 95% CI 81.2–96.8）**；50 集总耗时 473.6 s（9.47 s/集，含 res 缩放 + 环境 step + 视频录制）。
- 失败初始状态序号（0 起）：**12、27、31、49**。
- 成功步数：前 10 集视频时长均值 7.2 s（10 fps）→ 约 72 步（6.8–7.7 s）。
- 原始产物：`results/raw/smolvla_obj0_eval_info.json`、`results/raw/smolvla_obj0_metrics.csv`。
- 与 ACT / DP 对比：ACT 100% (92.9–100)、DP 100 步 96.0% (86.5–98.9)、SmolVLA 92.0% (81.2–96.8) —— **四组 CI 均重叠**，n=50 单 seed 下未显示策略差异；SmolVLA 评测耗时约为 ACT 的 5.7×（450M 模型 + 512×512 输入，bs 1）。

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

| demos | ACT | DP（100 步去噪；10 步见备注） |
|---|---|---|
| 10 | **50/50 · 100.0% (92.9–100.0)** | **49/50 · 98.0% (89.5–99.6)**（10 步：**49/50 · 98.0% (89.5–99.6)**） |
| 25 | **50/50 · 100.0% (92.9–100.0)** | **50/50 · 100.0% (92.9–100.0)**（10 步：**50/50 · 100.0% (92.9–100.0)**） |
| 44 | **50/50 · 100.0% (92.9–100.0)** | **48/50 · 96.0% (86.5–98.9)**（10 步：49/50 = 98.0%） |

**dp_n25（libero_object task 0，seed 0 嵌套子集 25 条示教，2026-12-21 实测）**

- 子集：`results/raw/episodes_obj0_n25.json`（与 n10 嵌套）。
- 训练：`scripts/run_ablation.sh` → DP 150k 步、bs 16、horizon 16 / n_action_steps 8 / crop 224、seed 1000、save_freq 50000（口径同主运行）。耗时 **3 h 07 min 48 s**（13:25:09→16:32:57，约 13.3 step/s，3.13 GPU·h）；峰值显存 6.8 GB。
- 评测（50 集、bs 5、seed 1000、`init_states=true`、256×256，两档去噪步数）：
  - 100 步：**50/50 = 100.0%（Wilson 95% CI 92.9–100.0）**，耗时 197.1 s（3.94 s/集），无失败回合。
  - 10 步：**50/50 = 100.0%（Wilson 95% CI 92.9–100.0）**，耗时 106.7 s（2.13 s/集），无失败回合。
  - 10 步去噪评测耗时降约 46%，成功率不变。
- 产物：`results/raw/dp_n25_eval_info.json`、`dp_n25_inf10_eval_info.json` 及对应 `*_metrics.csv`。

**act_n25（libero_object task 0，seed 0 嵌套子集 25 条示教，2026-12-21 实测）**

- 子集：`results/raw/episodes_obj0_n25.json`（与 n10 嵌套）。
- 训练：`scripts/run_ablation.sh` → ACT 260k 步、bs 16、chunk 20 / n_action 20、seed 1000、save_freq 50000（口径同主运行）。分两段：12-20 20:59:52 启动至 22:40 人工中断（训练至约 144.7k 步，落盘 100k ckpt）；12-21 11:31:02 以 `--resume=true` 从 100k 续训至 13:23:21 完成（160k 步用时 1 h 52 min 19 s，约 23.7 step/s）。累计墙钟 3 h 33 min（含重算至 100k 的 44.7k 步）；峰值显存 2.4 GB。
- 评测：50 集、bs 5、seed 1000、`init_states=true`、256×256；**50/50 = 100.0%（Wilson 95% CI 92.9–100.0）**，耗时 83.0 s（1.66 s/集）。
- 备注：n=10 / 25 / 44 三档 ACT 均为 50/50，CI 完全重叠 → 在这一个任务、单 seed、50 集下，ACT 对示教量（10 条起）不敏感；样本量不足以区分更细差异。
- 产物：`results/raw/act_n25_eval_info.json`、`results/raw/act_n25_metrics.csv`。

**dp_n10（libero_object task 0，seed 0 嵌套子集 10 条示教，2026-12-20 实测）**

- 子集：`results/raw/episodes_obj0_n10.json`（与 n25 嵌套）。
- 训练：`scripts/run_ablation.sh` → DP 150k 步、bs 16、horizon 16 / n_action_steps 8 / crop 224、seed 1000、save_freq 50000（口径同主运行）。耗时 **2 h 59 min 12 s**（17:52:55→20:52:07，约 13.95 step/s，0.99 GPU·h）；峰值显存 6.8 GB。
- 评测（50 集、bs 5、seed 1000、`init_states=true`、256×256，两档去噪步数）：
  - 100 步：**49/50 = 98.0%（Wilson 95% CI 89.5–99.6）**，耗时 280.9 s（5.62 s/集）；失败在初始状态序号 **26**（0 起）。
  - 10 步：**49/50 = 98.0%（Wilson 95% CI 89.5–99.6）**，耗时 133.9 s（2.68 s/集）；同样失败在序号 **26**。
  - 两档 CI 重叠、失败回合一致 → 该任务上 10 步去噪（耗时降约 52%）未损失成功率。
- 产物：`results/raw/dp_n10_eval_info.json`、`dp_n10_inf10_eval_info.json` 及对应 `*_metrics.csv`。
- 备注：n=10 的 DP（98.0%，89.5–99.6）与 44 条 DP 100 步（96.0%，86.5–98.9）CI 重叠；n=10 两策略 CI 重叠 → 50 集单 seed 下不能宣称差异。

**act_n10（libero_object task 0，seed 0 嵌套子集 10 条示教，2026-12-20 实测）**

- 子集：`results/raw/episodes_obj0_n10.json`（`scripts/make_ablation_subsets.py` seed 0 打乱 44 集取前 10，与 n25 嵌套）。
- 训练：`scripts/run_ablation.sh` → ACT 260k 步、bs 16、chunk 20 / n_action 20、seed 1000、save_freq 50000（口径同主运行）。耗时 **2 h 58 min 29 s**（14:52:37→17:51:06，约 24.3 step/s）；峰值显存 2.4 GB。
- 评测：50 集、bs 5、seed 1000、`init_states=true`、256×256；**50/50 = 100.0%（Wilson 95% CI 92.9–100.0）**，耗时 87.5 s。
- 备注：10 条示教同算力口径（260k 步）+ 单 seed，50 集样本下 CI 与 44 条运行完全重叠 → 不能据此宣称"10 条就够"；只能说明该任务上 ACT 对示教数量不敏感（社区同量级）。
- 产物：`results/raw/act_n10_eval_info.json`、`results/raw/act_n10_metrics.csv`。

**数据量消融汇总结论（libero_object task0，50 集，seed 0 嵌套子集，单 seed）**

| demos | ACT 训练耗时 | ACT 成功率 (CI95) | DP 训练耗时 | DP 100 步成功率 (CI95) | DP 10 步成功率 (CI95) | DP 评测耗时 100→10 步 |
|---|---|---|---|---|---|---|
| 10 | 2 h 58 min | 50/50 · 100.0% (92.9–100.0) | 2 h 59 min | 49/50 · 98.0% (89.5–99.6) | 49/50 · 98.0% (89.5–99.6) | 280.9 → 133.9 s |
| 25 | 3 h 33 min（含中断续训） | 50/50 · 100.0% (92.9–100.0) | 3 h 08 min | 50/50 · 100.0% (92.9–100.0) | 50/50 · 100.0% (92.9–100.0) | 197.1 → 106.7 s |
| 44 | 2 h 53 min | 50/50 · 100.0% (92.9–100.0) | 3 h 01 min | 48/50 · 96.0% (86.5–98.9) | 49/50 · 98.0% (89.5–99.6) | 180.4 → 105.2 s |

- **示教量**：ACT 三档均 50/50；DP 三档 96.0%–100.0%，全部 CI 重叠。在该任务、单 seed、n=50 下，**10 条示教与 44 条无统计显著差异**——但 95% CI 宽度约 ±7–8 个百分点（如 49/50 为 89.5–99.6），只能检测大效应，不能反证"数据量无影响"。
- **去噪步数**：DP 同 ckpt 下 10 步 vs 100 步成功率相同（n10 两档均 49/50 且同一失败序号 26；n25 两档均 50/50；n44 10 步 49/50 vs 100 步 48/50），CI 全重叠；评测耗时稳定下降 42%–52%（180–281 s → 105–134 s）。
- **耗时口径**：ACT 260k 步约 2 h 53 min–2 h 58 min；DP 150k 步约 2 h 59 min–3 h 08 min（GPU 共享/负载带来 ~5% 波动）；DP 评测耗时同配置下跨 run 有波动（180–281 s），仅作量级参考。
- 未完成/局限：仅 1 个任务 × 1 个 seed × 50 集；未覆盖 libero_spatial/goal/10 与多任务训练；若要检验数据量主效应需多种子 + 多任务 + 更多评测集。

## 4. 子步骤成功率

（见 `subgoal_events.jsonl` 汇总表，待补）

## 5. 口径偏差与限制

- [ ] 训练 seed 数（默认 1）
- [x] SmolVLA 批量/步数 vs 官方配方的差距说明：官方 bs 64 × 100k 步；本机 bs 8 × 20k 步（同 seed 单次），已在锚任务 A 实测 92.0%（81.2–96.8）
- [x] 硬件口径（4090 24GB）与耗时实录：ACT obj0 2 h 53 min、25.0 step/s、峰值 2.5 GB
- [x] 中途改动记录：cuDNN 9.1→pip 9.20 库前置；DP 加 `lerobot[diffusion]`；eval 用 batch 5（50 集 83 s）
- [ ] 锚任务单任务训练时，归一化 stats 仍沿用全数据集（数据集的默认行为），非单任务统计量
- [x] 成功步数：`lerobot-eval` 只保留前 10 集视频，步数均值由视频时长估算（10 fps）；失败回合（DP 的 45/47、SmolVLA 的 12/27/31/49）没有视频，做失败归因前需改 eval 或单独重跑这些初始状态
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

## 7. AgiBot World Beta task_327 · ACT（跨数据集，离线留出评测）

> 数据：AgiBot World Beta `task_327`（Pickup items in the supermarket；209 集 / 257,260 帧 / 30 fps；3 路 224×224 相机；`observation.state` 20 维、`action` 22 维）。179 训练 / 30 留出（seed 0）。真实机器人数据没有闭环仿真环境，报告**留出集动作预测误差（L1/MSE）**而非成功率；数据来源、字段定义、划分与评测协议见 `docs/AGIBOT.md`。

- 配置：ACT · 51.6M 参数 · bs 16 · chunk 50 / n_action_steps 25 · 100k 步 · seed 1000 · 3 相机 224×224。
- 训练：2026-12-21 18:06 启动，结果待填。
- 评测：`scripts/eval_agibot_offline.py`（30 留出集；stride 5；预测动作块 50 步 vs 真实未来动作），结果待填。
