# 项目 1 落地手册：单卡 RTX 4090 上的 VLA / 扩散策略复现 + 统一评测基准

> 目标仓库：`github.com/MorDream/libero-vla-bench`（`gh` 当前未登录，首次 push 前需 `gh auth login`）
> 硬件口径：1 × RTX 4090 24GB，≥64GB 内存，≥150GB 空闲磁盘，Linux（原生或 WSL2 均可，最终训练建议原生 Ubuntu + 驱动 550+）
> 软件口径：LeRobot v0.7.x（固定 tag/commit）、PyTorch 2.13.0 + torchvision 0.28.0（cu130，需驱动 ≥580；见 §4 第 11 条）、Python 3.12

---

## 0. 结论先行（4090 上的取舍）

| 事项 | 决策 | 依据 |
|---|---|---|
| 主线策略 | **ACT、Diffusion Policy、SmolVLA** 三者 | LeRobot 官方对 SmolVLA 的硬件指引：bs=8 约 10–16GB 显存；ACT 2–6GB；DP 8–14GB |
| VLA 选择 | **SmolVLA（450M，官方 LIBERO 配方）** | 24GB 内可微调；OpenVLA-OFT 为 7.5B，bf16 权重就 14GB，LoRA 微调最低约 22.5–27GB，4090 贴边只能 batch=1，官方是 8×A100/H100 跑 1–2 天 |
| OpenVLA-OFT | 降级为「可选加餐」：只推理评测，或按需租 1 天 A100 跑单 suite LoRA | 不作为 2–3 周主线的阻塞项 |
| 数据集 | 主：`lerobot/libero`（1.9GB，1693 集，4 套件 ×10 任务，8 维 state / 7 维 action，2×256×256 相机） | LeRobot 官方推荐；原版 `physical-intelligence/libero` 同 schema 但下载 69.9GB |
| 评测协议 | 4 套件全跑：每任务 10 集 = 400 集/策略（快速）；核心 2 任务加跑到 50 集/任务 | LeRobot 官方推荐口径：`--env.init_states=true`，同 seed，报 Wilson CI95 |
| 期望数字 | ACT/DP 复现 90–100% 量级；SmolVLA 单卡 4090 预期 **70–85%**（低于论文 ≈87%），如实写入口径限制 | 官方 SmolVLA LIBERO 配方 bs=64、100k 步；4090 只能 bs 8–16 |

**总预算**：GPU 时间约 55–75 小时；墙钟 2.5 周（12 个工作日，含调试）；现金 ≈ 0（仅电费。若做 OFT 加餐，租 1×A100-80G 约 ¥150–400/天）。

---

## 1. 先算账：显存、磁盘、时间

### 1.1 显存（24GB 内如何摆）

| 策略 | LeRobot 指引用量（bs=8） | 4090 建议起点 | 不够时 |
|---|---|---|---|
| ACT | 2–6 GB | `--batch_size=16`（可试 32） | 降 bs 到 8；ACT 极小，一般不会 OOM |
| Diffusion Policy | 8–14 GB | `--batch_size=16`（DP horizon=16、crop 224） | 降 bs 到 8；不要开默认 horizon=64 |
| SmolVLA | 10–16 GB | `--batch_size=8`，两相机 256×256 | 加 `--policy.freeze_vision_encoder=true`；再不够 bs 4 |
| OpenVLA-OFT | 推理 bf16 权重 ≈14GB；LoRA 训练 ≥22.5GB | 不建议训练 | 租 A100 或放弃 |

训练时挂一个监视：`nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv -l 10`。

### 1.2 磁盘（按 150GB 规划）

- 数据集：`lerobot/libero` 1.9GB（视频解码需 `torchcodec`）；可选 `agibot-world/AgiBotWorld-Alpha` sample 约 7GB（含转换产物约 15–20GB）
- Checkpoint：ACT 每份 ~0.3–0.5GB；DP 每份 ~1–2GB（含优化器状态更大）；SmolVLA 每份 ~1–3GB；`--save_freq=25000` 足够，别每 5k 存一份
- Eval 视频与日志：< 10GB（每个 rollout 10–30MB；只留失败样本与代表样本）

### 1.3 时间（4090 实测量级，来自社区复现与官方 recipe 换算）

| 运行 | 配置 | 4090 估计 |
|---|---|---|
| ACT 单任务（LIBERO-Object task0，44 条示教） | bs 16–32，260k 步 | 4–7 h |
| DP 单任务（同任务） | bs 16，150k 步，horizon 16 | 4–7 h |
| SmolVLA 四套件多任务 | bs 8–16，20k 步（先跑通） | 8–12 h |
| SmolVLA 四套件续训 | bs 8–16，累计 40–60k 步 | 再 12–24 h |
| 数据量消融 4 组（ACT/DP × 10 条/25 条，2 个锚任务） | 同主配置缩步数 | 合计 10–14 h |
| Eval：ACT/DP 单任务 50 集 | bs 5–10 | 0.3–0.8 h/次 |
| Eval：SmolVLA 四套件 400 集 | bs 1–2 | 6–10 h（快速版 80 集约 1.5–2 h） |

> 以上为量级估算，不是承诺值；以自己第一轮实测为基准再排后续队列。GPU 一次只跑一个任务，用 shell 队列串行跑，睡觉时挂机。

---

## 2. 目录与仓库结构（第 1 天就建好）

```
libero-vla-bench/
├─ README.md                 # 结论表 + 30 秒复现路径 + 口径限制
├─ docs/
│  ├─ PLAN.md                # 本文件
│  ├─ PROTOCOL.md            # 评测协议、子步骤定义、失败分类定义（先写死的规则）
│  ├─ RESULTS.md             # 主表（自动生成 + 人工解读）
│  └─ FAILURES.md            # 失败归因一页纸
├─ scripts/
│  ├─ env_setup.sh           # 装环境（幂等）
│  ├─ list_task_episodes.py  # 从 lerobot/libero 元数据挑某任务的 episode 列表
│  ├─ train_act.sh / train_dp.sh / train_smolvla.sh
│  ├─ eval_act.sh / eval_dp.sh / eval_smolvla.sh
│  ├─ subgoal_predicates.py  # 子步骤 0/1 判定（钩在 eval 循环里）
│  ├─ aggregate.py           # 汇总 eval JSON → results/raw/*.csv → 图 + 主表
│  └─ make_figs.py
├─ configs/                  # 每个运行一份 yaml（超参快照，便于复现）
├─ results/{raw,figures,summary.md}
├─ data/    (gitignored)
└─ outputs/ (gitignored)
```

**Git 提交节奏（每次修改一次 commit，够细但不刷屏）**

| 里程碑 | commit message | tag |
|---|---|---|
| 骨架 | `chore: init repo skeleton and plan` | — |
| 环境 | `feat(env): add pinned environment setup script` | — |
| 数据脚本 | `feat(data): task episode lister for lerobot/libero` | — |
| ACT 跑通 | `feat(baseline): act anchor run + eval logs` | `v0.1-act` |
| DP 跑通 | `feat(baseline): diffusion policy anchor run + eval logs` | `v0.2-dp` |
| SmolVLA | `feat(vla): smolvla finetune on libero (4090 recipe)` | `v0.3-smolvla` |
| 消融 | `feat(ablation): data scaling 10/25/all demos` | `v0.4-ablation` |
| 报告 | `docs: results, failure taxonomy and limitations` | `v1.0-report` |

`.gitignore`：`data/ outputs/ *.mp4 *.pt *.safetensors .venv/`。大文件放 HuggingFace Hub（数据集/权重）或 GitHub Release（视频压缩后），仓库只留脚本、configs、汇总 CSV、图、报告。

---

## 3. 分阶段执行步骤

### 阶段 0：环境与数据（第 1 天，半天～1 天）

```bash
# 1) 环境（Linux / WSL2）
conda create -n libero python=3.12 -y && conda activate libero
pip install "torch==2.13.0" "torchvision==0.28.0" --index-url https://download.pytorch.org/whl/cu130  # 驱动 570–579 改用 torch==2.11.0 torchvision==0.26.0 + cu128
git clone https://github.com/huggingface/lerobot.git && cd lerobot
git checkout v0.7.0            # 以仓库实际最新稳定 tag 为准，把 commit hash 写进 README
pip install -e ".[libero,smolvla,diffusion]"
export MUJOCO_GL=egl           # 无显示器渲染必须

# 2) 数据（首次运行会自动下，也可先手动拉）
hf download lerobot/libero --repo-type dataset --local-dir ./data/lerobot_libero
```

验证三件事（不做完不进入下一阶段）：
1. 读一条样本：`from lerobot.datasets import LeRobotDataset; ds = LeRobotDataset("lerobot/libero"); ds[0]` 看 `observation.images.image/image2` 是 256×256、`observation.state` 8 维、`action` 7 维。
2. `lerobot-eval --help` / `lerobot-train --help` 对照本手册的参数名（不同小版本 flag 可能改名，尤其 `--policy.load_vlm_weights`、`--policy.freeze_vision_encoder`）。
3. 跑通 `scripts/list_task_episodes.py`：读 `meta/episodes/*.parquet`（列里含 `task_index`、`episode_index`），配合 `meta/tasks` 得到「任务名 → episode 列表」。**不要用 `lerobot-edit-dataset` 切子任务**，社区在 0.7.0 上会报 `KeyError: 'meta/episodes/chunk_index'`；正确做法是训练时用 `--dataset.episodes='[...]'` 指定。

**选定的锚任务（全程固定，别中途换）**
- `libero_object` task 0：「pick up the alphabet soup and place it in the basket」（44 条示教，步数上限 280）
- `libero_10` task 0：「put both the alphabet soup and the tomato sauce in the basket」（33 条示教，上限 520，长程）
- 快速通路：用 `libero_object` task 0 打穿全链路，再接 `libero_10` task 0。
- 编号说明：以上「task 0」是**套件内序号**（用于 `--env.task_ids='[0]'`）；在 `lerobot/libero` 数据集里两个任务对应的**全局 `task_index`** 分别是 **24** 和 **5**（`list_task_episodes.py --task "<文本>"` 已实测 44 / 33 条，写入 `results/raw/episodes_{obj0,long0}.json`）。挑 episode 时一律按任务文本匹配，不要用 `--task-id 0`。

### 阶段 1：ACT 基线打穿（第 2–3 天）

```bash
# 先 smoke：200 步 + 1 集 eval，确认显存/日志/数据都通
lerobot-train \
  --dataset.repo_id=lerobot/libero --dataset.episodes='[<obj0 的 44 个 episode>]' \
  --policy.type=act --policy.chunk_size=20 --policy.n_action_steps=20 \
  --batch_size=16 --steps=200 --save_freq=200 --seed=1000 \
  --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=outputs/train/smoke_act_obj0

lerobot-eval \
  --policy.path=outputs/train/smoke_act_obj0/checkpoints/last/pretrained_model \
  --env.type=libero --env.task=libero_object --env.task_ids='[0]' \
  --env.init_states=true --env.observation_height=256 --env.observation_width=256 \
  --eval.n_episodes=1 --eval.batch_size=1 --seed=1000 \
  --output_dir=outputs/eval/smoke_act_obj0

# smoke 通过后跑满：260k 步、bs 16、每 25k 存一次（约 4–7h）
```

完成后：`python scripts/aggregate.py` 读 eval 输出里的 `pc_success` 与 `pc_success_ci95`，写进 `results/raw/act_obj0.csv`；贴一张成功/失败各一段的视频链接到 `RESULTS.md`。

### 阶段 2：Diffusion Policy 基线（第 4–5 天）

```bash
lerobot-train \
  --dataset.repo_id=lerobot/libero --dataset.episodes='[<同上>]' \
  --policy.type=diffusion --policy.horizon=16 --policy.n_action_steps=8 \
  --policy.crop_shape='[224,224]' \
  --batch_size=16 --steps=150000 --save_freq=25000 --seed=1000 \
  --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=outputs/train/dp_obj0
```
- DP 默认去噪 100 步，评测时先按默认，再补一个 `--policy.num_inference_steps=10` 的加速对照（记录延迟差与成功率差）。
- 与 ACT 用**同一批 50 个初始状态、同一 seed** 评测，否则不可比。
- 预期参考（社区同协议实测，单卡 RTX 5090）：Object task0 全量 44 条 → ACT 50/50、DP 50/50；LIBERO-10 task0 33 条 → ACT 46/50、DP 47/50。数字对不上先查三处：相机顺序/朝向、图像尺寸 256 vs 360、动作归一化口径。

### 阶段 3：SmolVLA 微调（第 6–8 天）

```bash
# 第一步：先只跑 20k 步，约 8–12h，确认 loss 下降曲线与 eval 有信号
lerobot-train \
  --policy.type=smolvla --policy.load_vlm_weights=true --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/libero --dataset.video_backend=torchcodec \
  --batch_size=8 --steps=20000 --save_freq=5000 --seed=1000 \
  --policy.device=cuda --output_dir=outputs/train/smolvla_libero

# 第二步：从 last checkpoint 续训到 40–60k 步（具体续训 flag 以 lerobot-train --help 为准，通常 --resume=true 或 --config_path=...）
```
- 显存紧就加 `--policy.freeze_vision_encoder=true`；仍紧就 bs 4。
- 官方配方是 bs 64 × 100k 步；4090 的 bs 8–16 意味着同等 step 下见到的样本只有 1/8–1/4，**所以报告里要写明「缩小批量复现」**，并把步数作为自变量。
- 评测用官方多套件命令，先 2 集/任务（80 集，快速）看趋势，最终 10 集/任务（400 集）：
```bash
lerobot-eval --policy.path=outputs/train/smolvla_libero/checkpoints/last/pretrained_model \
  --env.type=libero --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
  --eval.batch_size=1 --eval.n_episodes=10 --env.max_parallel_tasks=1 --seed=1000
```
- 调 `n_action_steps`（社区在 LIBERO 上实测：10 最好，30/50 明显掉）——固定一个值并在表里注明。

### 阶段 4：数据量消融 + 失败归因（第 9–10 天）

**消融**（固定 `libero_object` task 0 的 44 条示教，seed 0 固定抽样：10 条 ⊂ 25 条 ⊂ 全量）：
- 组：demos ∈ {10, 25, 44} × {ACT, DP}，共 6 组；每组的步数、batch 与主运行一致（别给小子集改步数——要么明确写「同算力口径」）。
- 参考结果（社区单种子）：10 条 → ACT 98%、DP 96%；25 条 → ACT 100%、DP 80%；44 条 → 均 100%。**单种子 + 50 集评测 = 区间很宽（±9–13pp），不构成显著性结论**；报告里给 Wilson CI 并明确写「单种子」。
- 用 `--dataset.episodes` 传子集列表即可，不需要新数据集。
- 队列脚本：`scripts/run_ablation.sh`（顺序 act_n10 → dp_n10 → act_n25 → dp_n25；每 job 训练→剪中间 ckpt→50 集评测→落 `results/raw/*`；阶段标记 + `--resume=true` 断点续训，服务器重启后重跑即可续上；状态写 `logs/ablation/status.{log,tsv}`）。

**子步骤与失败分析**（写进 `docs/PROTOCOL.md`，规则先定死再跑）：
- LIBERO 原生只给最终成功/失败 → 子步骤判定自写 predicate：如「抓取成功 = 物体 z 高出初始 ≥3cm」「放置成功 = 物体 xy 进入目标容器半径内」「释放 = 夹爪张开 > 阈值」。写进 `scripts/subgoal_predicates.py`，在 eval 循环每步读 robosuite 状态，输出 `subgoal_events.jsonl`。**只对 2 个锚任务做**，并声明 predicate 是启发式近似。
- 失败分类（6 类，人工看视频打标，每策略抽 10–15 个失败 episode）：①空抓/滑脱 ②抓错物体 ③运动碰撞/碰倒 ④放置偏移未入容器 ⑤超时（步数耗尽）⑥其他。产出堆叠柱状图 + 3 段失败视频。
- 每个策略记录：成功率(Wilson CI)、成功步数均值、每 action 推理延迟（ms）、峰值显存、训练 GPU 小时、数据集版本 revision。

### 阶段 5：报告与发布（第 11–12 天）

- `README.md`：一张主结果表（ACT / DP / SmolVLA × 4 套件 + 平均，带 CI）+ 30 秒复现命令 + 口径限制。
- `docs/RESULTS.md`：主表解读 + 消融曲线（demos–success）+ 延迟/显存表。
- `docs/FAILURES.md`：失败归因一页纸（对齐 JD 里的「失败 Case 归因 / 数据闭环 / 评测体系」）。
- 权重/关键 checkpoint 传 HF Hub（`MorDream/...`），视频放 Release，tag `v1.0-report`。

### 可选加餐（只有前面全部完成才做，否则直接跳过）
- **OpenVLA-OFT**：先用官方 LIBERO checkpoint 在 4090 上做**推理评测**（bf16 权重 14GB，能推），把它的成功率作为「7B 量级参照」放进表里；如需自己微调，按量租 1 天 A100-80G 用官方 LoRA 配方跑单 suite，结果单列并注明硬件差异。
- **AgiBot World 交叉验证**：下 ~7GB sample（task 390）→ `OpenDriveLab/AgiBot-World` 的 `scripts/convert_to_lerobot.py` 转 LeRobot 格式 → 同配置跑一遍 ACT/DP 的 smoke，证明你的流程对真实机器人数据同样成立（1 天，选做）。

---

## 4. 已知坑清单（提前避）

1. **切子集**：不要用 `lerobot-edit-dataset` 切 `lerobot/libero`（0.7.0 KeyError）；用 `--dataset.episodes='[...]'`。
2. **图像尺寸**：eval 必须显式 `--env.observation_height=256 --env.observation_width=256`；默认 360×360 不会报错但分布错位。
3. **归一化口径**：ACT/DP 会沿用整个数据集的统计量而非单任务子集（社区已指出）；正文写明。比较两种策略时二者口径一致即可。
4. **eval 口径**：`--env.init_states=true` + 同 seed + 同初始状态集；软重置（`--env.hard_reset=false`）更快但与硬重置非逐位一致，先在快速对照里用，最终数字用默认硬重置。
5. **n_action_steps 影响巨大**：报告固定值；SmolVLA 建议 10，ACT 20，DP 8。
6. **视频解码 CPU 瓶颈**：`--dataset.video_backend=torchcodec`，确认有 ffmpeg/解码库；DataLoader worker 按 CPU 核数调。
7. **版本漂移**：把 lerobot commit、torch 版本、数据 revision 全写进 `README`；参数名以 `--help` 为准。
8. **别把 `push_to_hub` 忘了设 false**（默认可能往你自己账号推）。
9. **长任务开局物体在空中**：LIBERO-10 前 ~10 步物体未落稳，必要时 `--eval.settle_steps` 或固定 no-op 预热，并保证视频里看得出来。
10. **显存**：`budget 24GB`，任何一次 OOM 优先降 `batch_size`，不要去改输入分辨率。
11. **torch 版本别盲升**：LeRobot v0.7.0 约束 `torch>=2.7,<2.16.0`、`torchvision>=0.22,<0.30.0`、`torchcodec>=0.3,<0.18`。当前最新的 torch 2.16.0 与 torchcodec 1.0 会被拒绝；固定 **torch 2.13.0 + torchvision 0.28.0（cu130，驱动 ≥580）**，驱动 570–579 用 **torch 2.11.0 + torchvision 0.26.0（cu128）**，驱动 ≥560 用 2.13.0 的 cu126 轮子。torchcodec 0.17 要求 torch ≥2.11，不要低于 2.11。`scripts/env_setup.sh` 已按此固定（可用 `PYTORCH_VERSION` / `CUDA_INDEX` 覆盖）。
12. **系统老 cuDNN 抢跑导致训练第一步就崩溃**：`torch.cuda.is_available()` 和 MuJoCo 都能过，但 `lerobot-train` 跑到第一个卷积就 `Aborted (core dumped)`：`Could not load symbol cudnnGetLibConfig. Error: /usr/lib/x86_64-linux-gnu/libcudnn_graph.so.9: undefined symbol`。原因是系统自带 cuDNN 9.1（`/usr/lib/x86_64-linux-gnu`）在 `LD_LIBRARY_PATH` 里排在 pip 装进环境的 cuDNN（`site-packages/nvidia/cudnn/lib`，9.20）前面。修复：把 `site-packages/nvidia/*/lib` 前置到 `LD_LIBRARY_PATH`，`scripts/env_setup.sh` 已写入 `activate.d/01_nvidia_libs.sh`。验证：`python -c "import torch,torch.nn as nn; x=torch.randn(2,3,32,32,device='cuda'); print(nn.Conv2d(3,8,3,padding=1).cuda()(x).shape, torch.backends.cudnn.version())"` 应输出 `torch.Size([2, 8, 32, 32]) 92000`。
13. **系统盘小 + 网络慢的服务器**：conda 环境、HF 缓存、数据集、权重、`outputs` 全放数据盘；用 `CONDA_ENV_PREFIX=/root/gpufree-data/envs/libero`、`LEROBOT_INSTALL=wheel`（github 不通时走清华 PyPI 镜像 `pip install "lerobot[libero,smolvla,diffusion]==0.7.0"`）。LIBERO 资产（`lerobot/libero-assets`，422MB）默认落在 `~/.cache/libero/assets`；提前 `hf download lerobot/libero-assets --repo-type dataset --local-dir <数据盘>/libero_assets` 并软链到 `site-packages/libero/libero/assets`，否则首次建环境会现下 10 分钟。数据用 `--dataset.root=<数据盘>/lerobot_libero` 从本地读，避免再复制一份到 `HF_LEROBOT_HOME`；实测同一集读取从 210s（边下边读）降到 1.0s。

---

## 5. 验收清单（做完这些就算交付）

- [ ] 仓库 `libero-vla-bench` 至少 8 个有意义的 commit、4 个 tag；README 含主表与复现命令
- [ ] ACT、DP 在 2 个锚任务上各有 ≥50 集评测，带 Wilson CI
- [ ] SmolVLA 在 4 个套件上跑完 10 集/任务（400 集），附显存/耗时/延迟
- [ ] 数据量消融：10/25/44 条 × {ACT, DP}，折线图
- [ ] 失败分类堆叠图 + 3 段失败视频；子步骤事件 JSONL 与 predicate 说明
- [ ] `LIMITATIONS.md`（或 README 一节）：单种子、缩小批量、predicate 启发式、渲染偏移、硬件口径
- [ ] 1 篇 1–2 页的项目笔记（可放知乎/公众号/GitHub README），可作面试讲述稿
