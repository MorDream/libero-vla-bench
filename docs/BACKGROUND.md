# 背景知识（BACKGROUND）

> 读者假设：会 Python / PyTorch，做过分类或检测，但没接触过机器人模仿学习。
> 读完这份文档，你应该能：看懂 `PLAN.md` 里每条命令在做什么、每个张量的形状；知道 ACT / Diffusion Policy / SmolVLA 各自是什么、为什么 4090 上要这样取舍；能独立打开 `lerobot/libero` 的一条数据并说清每一列的含义；能向面试官解释「成功率 + Wilson CI」「init_states」「子步骤 predicate」是什么意思。
>
> 文档地图：**本文（是什么）** → [`PLAN.md`](PLAN.md)（怎么做）→ [`PROTOCOL.md`](PROTOCOL.md)（按什么口径算）→ `RESULTS.md` / `FAILURES.md`（填结果）。

---

## 1. 问题设定：从示教里学操作策略

### 1.1 一句话定义

机器人操作策略就是一个函数：

```
π: (当前及最近的相机图像 o_t, 本体状态 s_t, [可选：语言指令 l]) → 接下来一段动作 a_t, a_{t+1}, ..., a_{t+k-1}
```

- **模仿学习 / 行为克隆（Behavior Cloning, BC）**：我们不写奖励函数、不做强化学习，而是收集人类遥操作示教 `(o, a)`，用监督学习让 π 去拟合示教动作。本仓库三个模型全部是 BC。
- **VLA（Vision-Language-Action）**：把「语言指令 l」也作为输入的策略，通常底座是一个预训练视觉语言模型（VLM），再加一个输出连续动作的模块。SmolVLA、OpenVLA-OFT 属于这类；ACT、Diffusion Policy 不是（单任务、不读语言）。
- **本体感觉（proprioception）**：机器人自己的关节/末端状态，对应数据里的 `observation.state`。相机看外部世界，state 告诉策略「我的手现在在哪、夹爪张多大」。

### 1.2 BC 的三个核心困难（也是三个模型的出发点）

1. **误差累积 / 协变量偏移（covariate shift）**
   训练时策略只见过示教轨迹上的状态；部署时它自己的一点点偏差会把机器人带到示教分布之外的状态，那里没有训练数据，误差继续放大。ACT 的解法是**一次预测一段动作（action chunk）而不是单步**，减少「每步都要重新决策」的次数，并让相邻动作更连贯。
2. **示教是多模态的（multimodal）**
   同一个任务，人类可能从左边绕也可能从右边绕。用 L1 / MSE 回归会学到「两条路的平均值」——一条都不对。Diffusion Policy 用条件扩散模型建模整个动作分布；SmolVLA 用 flow matching；ACT 用一个 CVAE 隐变量 z 吸收示教风格。
3. **开环执行 vs 闭环重规划（receding horizon）**
   一次推理得到 k 步动作（一块 chunk），但实际只执行前 n 步（`n_action_steps`），然后拿新观测重新推理。`n_action_steps` 太小 → 推理频繁、延迟高；太大 → 块内开环太久、对扰动不敏感。**这是三个模型最敏感的超参之一**（`PROTOCOL.md` 已固定：ACT 20 / DP 8 / SmolVLA 10）。
   折中方案还有 **temporal ensembling**（ACT 可选，每次只执行 1 步，把重叠 chunk 的预测按指数权重平均），本仓库不启用。

### 1.3 本仓库的「输入 → 输出」总览

| 项 | 形状（单样本） | 说明 |
|---|---|---|
| 图像（第三人称） | `3 × 256 × 256`，float | `observation.images.image`（agentview） |
| 图像（腕部） | `3 × 256 × 256`，float | `observation.images.image2`（eye-in-hand） |
| 状态 | `8` 维向量 | 末端位置 3 + 末端姿态（轴角）3 + 夹爪两指开合 2 |
| 语言指令 | token 序列 | SmolVLA 用；ACT / DP 忽略 |
| 动作块 | `k × 7`，k ∈ {20, 16, 50} | 每步 7 维：末端 6 维增量 + 夹爪 1 维 |

---

## 2. LIBERO 基准

### 2.1 是什么

LIBERO（arXiv:2306.03310）原本是研究「终身学习 / 知识迁移」的机器人操作基准，后来因为场景统一、自带语言指令，成为 VLA 与模仿学习最常用的评测集。它建立在 **robosuite + MuJoCo** 之上：一个 7 自由度 Franka Panda 机械臂 + 两指夹爪，在桌面上做抓取、放置、开抽屉、开炉灶等任务。

- 仓库：<https://github.com/Lifelong-Robot-Learning/LIBERO>
- 五个套件、共 130 个任务；本仓库只跑其中 **4 个标准套件共 40 个任务**，对应 HF 上预处理的 `lerobot/libero`：

| 套件 | CLI 名 | 任务数 | 考什么 |
|---|---|---|---|
| LIBERO-Spatial | `libero_spatial` | 10 | 同一组物体，按空间关系指定目标（「放进盘子里」「放进盒子里」） |
| LIBERO-Object | `libero_object` | 10 | 识别并操纵不同物体本身 |
| LIBERO-Goal | `libero_goal` | 10 | 同一场景、不同目标条件（开/关、放/倒） |
| LIBERO-Long（LIBERO-10） | `libero_10` | 10 | 长程多阶段任务（一次操作多个物体） |
| LIBERO-90 | `libero_90` | 90 | 短程任务，**本仓库不用** |

> 数据集实际数字（取自 `lerobot/libero` 的 `meta/info.json`）：**1,693 集 / 273,465 帧 / 40 个任务，fps = 10**，平均一集约 162 帧（16 秒）。`robot_type = "panda"`，格式版本 v3.0，视频编码 AV1。

### 2.2 观测与动作空间（和 LIBERO 环境原生口径一致）

| 数据键 | 形状 | 含义 |
|---|---|---|
| `observation.images.image` | 256×256×3 | agentview，固定第三人称相机 |
| `observation.images.image2` | 256×256×3 | robot0_eye_in_hand，腕部相机 |
| `observation.state` | 8 | `[eef_pos(3), eef_axis_angle(3), gripper_qpos(2)]` |
| `action` | 7，∈ [-1, 1] | 末端 6 维增量（位移 3 + 轴角旋转 3）+ 夹爪 1 维 |

> 关于动作的意义：LIBERO 默认用 robosuite 的 `OSC_POSE` 控制器、**相对（delta）模式**。每个动作不是关节力矩，而是「末端在操作空间里往哪动一点 + 夹爪开合」。夹爪一维的正负对应开/合（robosuite Panda 约定：正趋于闭合、负趋于张开）。LeRobot 的 LIBERO 环境支持 `relative`（默认，与数据集一致）和 `absolute` 两种模式，**必须匹配**：用相对数据训出来的策略只能在 `relative` 下评测。这就是 `PROTOCOL.md` 固定 `--env.control_mode=relative` 的原因。

### 2.3 episode 的生命周期

```
reset(选择第 i 个初始状态) → 循环 { obs = env 渲染; a = policy(obs); env.step(a); 检查 success }
                                  直到 success == True（判成功）或步数达到上限（判失败）
```

- **初始状态固定**：每个任务自带 50 个预先保存的初始状态（物体摆放不同）。评测时 `--env.init_states=true` 表示「用这些预存初始状态、按固定 seed 选」，而不是每次让物体随机掉落。这样同一个 seed 下所有策略面对的是**同一批初始摆放**，成功率的差异才反映策略本身。
- **hard reset vs soft reset**：默认每个回合重建整个仿真（慢但确定）；`--env.hard_reset=false` 跳过重建（快，但物理状态和渲染不是逐位一致）。快速迭代可用，**最终数字用默认 hard reset**。
- **成功判定**：每个任务由 BDDL 文件（行为树形式的谓词，如 `in(soup, basket) ∧ on(...)`）定义目标条件，环境每步检查，原生只给「最终成功/失败」一个布尔值。没有原生稠密奖励——所以子步骤成功率要自己写 predicate（见 §5.3）。
- **两个锚任务**（`PROTOCOL.md` 已写死）：
  - A：`libero_object` task 0，任务文本「pick up the alphabet soup and place it in the basket」，44 条示教，上限约 280 步。
  - B：`libero_10` task 0，任务文本「put both the alphabet soup and the tomato sauce in the basket」，33 条示教，上限约 520 步。
  - 这里的「task 0」是**套件内序号**（LIBERO benchmark 的任务顺序，也是 `lerobot-eval --env.task_ids` 用的编号）。`lerobot/libero` 数据集里的**全局 `task_index` 是另一套编号**（见 §4.4 第 2 条）：A 的全局 `task_index` 是 24，B 是 5。挑 episode 时按任务文本匹配最稳妥。
  选 A 因为最短、最好调试；选 B 因为它是长程多阶段，能暴露 ACT/DP 在长 horizon 上的问题。

---

## 3. 三个模型

三个模型打印出来的样子都是「吃观测、吐动作块」，但训练目标与结构性假设完全不同：

| | ACT | Diffusion Policy | SmolVLA |
|---|---|---|---|
| 来源 | Zhao et al., RSS 2023（ALOHA） | Chi et al., RSS 2023 | HuggingFace, 2025 |
| 参数量 | ~80M | 约 1 亿量级（随 `down_dims`） | 450M（VLM ~350M + action expert ~100M） |
| 读语言指令 | 否 | 否 | 是 |
| 大规模预训练 | 无（仅 ImageNet 初始化 ResNet-18） | 无（ResNet-18 初始化） | 有（SmolVLM2 + 社区机器人数据） |
| 动作块生成方式 | 确定性回归（L1）+ CVAE 隐变量 | 扩散去噪（DDPM，默认 100 步） | Flow matching（默认 10 步积分） |
| 推理成本 | 最低（1 次前向） | 最高（每次重规划 100 次 UNet 前向） | 中（VLM 前向 + 10 步 action expert） |
| 4090 (24GB) 上 | 轻松 | 轻松 | 能微调，但只能缩小批量 |

### 3.1 ACT — Action Chunking with Transformers

- 论文：<https://arxiv.org/abs/2304.13705>；LeRobot 文档：<https://huggingface.co/docs/lerobot/en/act>
- **输入**：2 路 RGB + 8 维 state（可选语言无）。
- **结构**（LeRobot v0.7.0 默认值）：
  1. 每个相机过一路 **ResNet-18**（ImageNet 预训练），把最后一层的特征图展平成 token 序列；
  2. 加一个 state token（线性投影到 512 维）和一个 CVAE 隐变量 token `z`（32 维）；
  3. Transformer **Encoder**：4 层，`d_model=512`，8 头，前馈 3200；
  4. Transformer **Decoder**：1 层，用 `chunk_size` 个查询 token 与编码器做交叉注意力，一次输出 `chunk_size × 7` 个动作。
- **CVAE 的用法**（关键理解点）：训练时另一个小编码器从「state + 真实动作块」推断出 z 的均值/方差，z 采样后喂给解码器，损失为

  `L = L1(预测动作块, 真实动作块) + β · KL(q(z) | N(0, I))`，β = `kl_weight` = 10。

  推理时**没有真实动作块可看，直接取 z = 0（先验均值）**。直觉：z 承担「这次示教的风格」，训练时用来解释数据的多模态性，推理时取期望风格保证稳定。
- **输出与执行**：预测 `chunk_size` 步，实际执行 `n_action_steps` 步后重新规划。本仓库配置 `chunk_size=20, n_action_steps=20`（20 步执行完再推理，开销最小）；LeRobot 默认是 100/100，属于 ALOHA 风格的配置，对 LIBERO 这样步数短的任务偏长。
- **训练**：AdamW，学习率 1e-5（backbone 同为 1e-5），无学习率调度器；本仓库 260k 步、bs 16（4090 上约 4–7 h / 单任务）。
- **优点**：训练快、数据效率高、推理一次前向；**缺点**：不读语言、没有预训练、对多模态动作的建模只是用隐变量近似。
- 原始 ACT 还带遥操作硬件（ALOHA）的故事，所以常被称为「低成本双臂模仿学习」方案；在 LIBERO 上它是最强的轻量基线之一。

### 3.2 Diffusion Policy

- 论文：<https://arxiv.org/abs/2303.04137>；官方实现：<https://github.com/real-stanford/diffusion_policy>
- **核心思想**：不直接回归动作，而是学「在观测条件下对纯高斯噪声逐步去噪、还原出一段动作轨迹」的过程。动作块的多模态分布天然被扩散模型表达。
- **输入**：最近 `n_obs_steps=2` 帧观测（每帧 2 路 RGB + state），即包含当前帧与上一帧；**输出** `horizon=16` 步动作。
  > 注意：LeRobot v0.7.0 的默认值是 `horizon=64, n_action_steps=32`，那是为 PushT 等任务调的。本仓库按原论文常用设置改成 **16 / 2 / 8**，并加 `crop_shape=[224, 224]`（训练随机裁剪、评测中心裁剪），这几项都在 `configs/runs.yaml` 里显式写死。
- **结构**（LeRobot v0.7.0）：
  1. 每个相机独立一路 ResNet-18（每相机一个 RGB encoder），经 Spatial Softmax（32 个关键点）得到观测嵌入；对 2 个历史帧分别编码；
  2. 一维卷积 **U-Net**（`down_dims=(512, 1024, 2048)`，卷积核 5，GroupNorm 8 组）作为去噪网络；
  3. 输入是「加噪动作块 `a_t + σ_t·ε` + 时间步 t + 观测嵌入（FiLM 调制）」，预测噪声 `ε`。
- **训练目标**：DDPM，训练 100 个扩散步（`num_train_timesteps=100`），`squaredcos_cap_v2` 噪声调度，优化 `ε` 的均方误差：

  `L = E_{t, a_0, ε} || ε - ε_θ(a_t 加噪后的动作, t, 观测) ||²`

- **推理**：从 `a_T ~ N(0, I)` 开始，反向跑 `num_inference_steps` 步（默认与训练相同 = 100）得到动作块，执行 `n_action_steps=8` 步后**丢弃剩余动作、拿新观测重新规划**。
  → 这就是 DP 慢的原因：每 8 个环境步就要做 100 次 U-Net 前向。`--policy.num_inference_steps=10` 可大幅加速，但去噪不充分会掉成功率——所以 `PLAN.md` 要求把「默认 vs 10 步」作为一组对照来报告延迟与成功率。
- **归一化与裁剪**（易被忽略的差异）：LeRobot v0.7.0 的 DP 对 state / action 默认用 **MIN_MAX** 归一化（映射到 [-1, 1]，因为扩散的 `clip_sample` 假设数据在 [-1, 1]），图像用 MEAN_STD；而 ACT 全部用 MEAN_STD。**跨策略比较时两者都从各自 checkpoint 的 normalizer 取统计量，只要同策略内子集一致就可比**，但写报告要注明口径。
- **优点**：多模态动作分布表达好、稳定、无需预训练；**缺点**：推理慢（延迟能差一个量级）、不读语言。

### 3.3 SmolVLA

- 博客：<https://huggingface.co/blog/smolvla>；论文：arXiv:2506.01844；LeRobot 文档：<https://huggingface.co/docs/lerobot/en/smolvla>
- **定位**：HuggingFace 的 450M 开源 VLA，目标是在消费级 GPU（甚至 MacBook）上微调和推理。由两部分组成：
  1. **VLM 底座**：SmolVLM2（SigLIP 视觉编码器 + SmolLM2 语言解码器，配置 `SmolVLM2-500M-Video-Instruct`，只用前 16 层，跳过高层以省算力）。图像经 resize + padding 到 512×512、减少视觉 token 数；语言指令 tokenize 后与图像、state token 一起送入；8 维 state 先 padding 到 `max_state_dim=32` 再线性投影成 1 个 token。
  2. **Action expert（动作专家）**：约 1 亿参数的小 Transformer，隐藏宽度是 VLM 的 0.75 倍；自注意力（SA）与交叉注意力（CA）**交替排列**（每 2 层 SA 夹 1 层 CA？配置 `self_attn_every_n_layers=2`），因果地对动作 token 做自注意力，保证轨迹连贯；通过**交叉注意力读取 VLM 的输出特征**，保证动作以感知和指令为条件。
- **训练目标：条件 Flow Matching**。训练时随机取时间 τ ∈ [0, 1]，给真实动作块加噪得到 `a_τ = (1-τ)·噪声 + τ·真实动作`，让网络预测「把噪声推向数据的速度场」`u = 真实动作 - 噪声`，损失为 `|| v_θ(a_τ, τ | 观测, 指令) - u ||²`。它在数学上与扩散同源，但推理时可以用很少的 Euler 积分步（`num_steps=10`）从纯噪声走到动作块，**非自回归、比逐 token 解码快**。输出动作块 `chunk_size=50`，执行 `n_action_steps` 步后重规划（本仓库评测取 10）。
- **预训练数据**：约 487 个 LeRobot 社区 SO-100 数据集、约 1,000 万帧、30 FPS、不到 3 万条 episode；规模比 OpenVLA / π0 小一个量级以上，但在 LIBERO 上仍与更大模型打平或超过。它还支持**异步推理**（推理与执行解耦，实测响应快 ~30%）——这是部署话题，本仓库评测用同步方式即可。
- **两条微调路线（务必分清）**：
  - `--policy.type=smolvla --policy.load_vlm_weights=true`：**从 VLM 预训练权重初始化、action expert 从零训**。LeRobot 官方 LIBERO 配方就是这条：`bs=64, steps=100000`。
  - `--policy.path=lerobot/smolvla_base`：从**已在社区机器人数据上预训练好的 SmolVLA** 出发微调。官方说 20k 步在单张 A100 上约 4 小时。
- **LeRobot v0.7.0 的默认冻结策略**：`freeze_vision_encoder=true`、`train_expert_only=true`——默认只训 action expert 与 state 投影层。这正是 4090 能跑起来的原因之一；要全量微调需显式关掉，但 24GB 显存吃紧。
- **4090 上的现实**：官方 LIBERO 配方是 bs 64 × 100k 步；本机只能 `bs=8–16 × 40–60k 步`（显存不够再 `freeze_vision_encoder`）。同等步数下看过的样本只有官方的 1/4–1/8，**预期成功率 70–85%，低于论文的 ~87%**。这不是 bug，是硬件口径差异，必须如实写入 `LIMITATIONS`。
- **优点**：能读语言、有预训练、多任务泛化好；**缺点**：显存/步数敏感、对 `n_action_steps` 极敏感（社区实测 10 最好，30/50 明显掉）、训练慢。

### 3.4 OpenVLA-OFT（可选加餐，不是主线）

- 7B 级 VLM（Prismatic-7B：DINOv2 + SigLIP + Llama-2-7B），OFT 指并行解码 + 动作分块 + 连续动作 L1 回归 + LoRA 微调。
- 在 4090 上：bf16 权重就占约 14GB，LoRA 训练需要 22.5–27GB，官方用 8×A100 跑 1–2 天。**本仓库只把它留作「用官方 LIBERO checkpoint 做纯推理评测」或租一天 A100 的单 suite 对照**，永远不阻塞主线。
- 仓库：<https://github.com/moojink/openvla-oft>

---

## 4. 数据：从示教到 LeRobotDataset v3

### 4.1 上游：LIBERO 原始数据长什么样

原始 LIBERO 按任务存 HDF5：每个任务一个 `.hdf5`，里面有 `data/demo_0 ... demo_n`，每条 demo 含：

- `actions`：`(T, 7)`，即上面说的 7 维 OSC_POSE 相对动作；
- `obs/agentview_rgb`、`obs/eye_in_hand_rgb`：两个视角的 RGB 帧；
- `obs/ee_pos (3)`、`obs/ee_ori (3)`、`obs/gripper_states / gripper_qpos (2)`、`obs/joint_states (7)`；
- `dones`、`states`（展平的 MuJoCo 状态）等。

`lerobot/libero` 就是把这些 HDF5 转成 LeRobot 统一格式并上传的结果（还有一份 `HuggingFaceVLA/libero`，字段完全相同，区别是图像以 PNG 存进 parquet、下载体积 69.9GB；我们用的 `lerobot/libero` 把图像编码成 MP4，只有 1.9GB）。**你不需要自己转换**，知道「8 维 state 和 7 维 action 是怎么来的」即可。

### 4.2 LeRobotDataset v3.0 的磁盘结构

```
lerobot/libero/                        # 本地目录（hf download 的 --local-dir）或 HF cache
├── meta/
│   ├── info.json                      # 版本、fps、特征 schema、总数、路径模板
│   ├── stats.json                     # 全数据集的 mean/std/min/max/分位数（归一化用）
│   ├── tasks.parquet                  # task_index ↔ 任务文本（40 行）
│   └── episodes/chunk-000/file-000.parquet   # 每行一个 episode 的元数据
├── data/chunk-000/file-000.parquet    # 每行一帧：state、action 与簿记列
└── videos/                            # 每个相机一个目录；多个 episode 拼进同一个 mp4
    ├── observation.images.image/chunk-000/file-000.mp4
    └── observation.images.image2/chunk-000/file-000.mp4
```

v3 与旧版（v2.1）最大的不同：**不再是「一个 episode 一个 parquet + 一个 mp4」**，而是很多 episode 拼进少数几个大文件（默认每个 data 文件约 100MB、视频约 200–500MB、每 1000 个文件一个 chunk 目录）。因此：

- **在 v3 里绝不能靠文件名定位 episode**，episode 的边界全部记录在 `meta/episodes/*.parquet` 里；
- `meta/episodes` 每行一个 episode，关键列：

| 列 | 含义 |
|---|---|
| `episode_index` | 全局 episode 编号（0 起） |
| `tasks` | 该 episode 的任务文本列表 |
| `length` | 帧数 |
| `dataset_from_index` / `dataset_to_index` | 该 episode 在全局帧序号中的起止（左闭右开），直接用来切 `data` 表 |
| `data/chunk_index`、`data/file_index` | 帧数据在哪一个 `data/chunk-XXX/file-YYY.parquet` |
| `videos/<key>/chunk_index`、`file_index` | 对应相机视频在哪个 mp4 |
| `videos/<key>/from_timestamp`、`to_timestamp` | 该 episode 在该 mp4 里的起止时间（秒），加载器按时间戳 seek 取帧 |
| `stats/<feature>/<stat>` | 该 episode 级别的统计量（mean/std/min/max/count 等） |
| `meta/episodes/chunk_index`、`file_index` | 本元数据文件自身的位置 |

- `data/chunk-000/file-000.parquet` 每行是一帧，列如下（图像不在 parquet 里）：

| 列 | 类型 | 含义 |
|---|---|---|
| `index` | int64 | 全局帧序号（0 起，跨 episode 连续） |
| `episode_index` | int64 | 属于哪个 episode |
| `frame_index` | int64 | episode 内第几帧（0 起） |
| `timestamp` | float32 | 合成时间戳 = `frame_index / fps`（fps=10 → 0.0, 0.1, 0.2, …） |
| `task_index` | int64 | 指向 `meta/tasks.parquet` 的任务编号 |
| `observation.state` | list\<float32\>[8] | 本体状态 |
| `action` | list\<float32\>[7] | 动作 |

- `meta/info.json` 的 `features` 字段就是 Schema 契约，`lerobot/libero` 的实际内容：

| 特征键 | dtype | shape | 备注 |
|---|---|---|---|
| `observation.images.image` | video | [256, 256, 3] | AV1 / yuv420p / 10 fps，agentview |
| `observation.images.image2` | video | [256, 256, 3] | 同上，腕部相机 |
| `observation.state` | float32 | [8] | |
| `action` | float32 | [7] | |
| `timestamp` | float32 | [1] | |
| `frame_index` / `episode_index` / `index` / `task_index` | int64 | [1] | 簿记列 |

顶层汇总字段：`codebase_version="v3.0"`、`robot_type="panda"`、`fps=10.0`、`total_episodes=1693`、`total_frames=273465`、`total_tasks=40`、`chunks_size=1000`，以及路径模板 `data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet`、`videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4`。

- `meta/stats.json`：对每个数值/视觉特征存 `mean / std / min / max / count / q01 … q99`。训练时策略的 normalizer 就拷这里的统计量，**并且统计量会被存进 checkpoint**。注意：它是**全 40 个任务**聚合出来的，不是单任务子集；子集训练的 run 也沿用它（`PROTOCOL.md` §6 已声明这一口径）。
- 视频为什么能对上帧：每个 mp4 里第 `frame_index` 帧的时间戳恰好是 `frame_index / fps`（`fps=10`），加载器按 `timestamp` 加 `tolerance_s=1e-4` 去 seek。**所以 `delta_timestamps` 里的偏移必须是 `1/fps` 的整数倍**（0.1s 的倍数），否则 `check_delta_timestamps` 直接报错。

### 4.3 一条训练样本是怎么拼出来的

读取器（`LeRobotDataset.__getitem__`）对给定的锚点帧 `t`，按 `delta_timestamps` 取：

- **观测**：当前帧（或最近 `n_obs_steps` 帧）的 2 路图像 + `observation.state`；
- **动作块**：`action[t : t + chunk_size]`（ACT 20 步 / DP horizon 16 步 / SmolVLA 50 步）。当 `t` 靠近 episode 末尾、窗口越过结尾时，用最后一帧动作补齐并标 `action_is_pad=True`，损失里屏蔽这些位置。

以本仓库配置为例（B = batch size）：

| 策略 | 图像 | state | 动作目标 |
|---|---|---|---|
| ACT | `(B, 2, 3, 256, 256)`（2 个相机拼在相机维） | `(B, 8)` → MEAN_STD 归一化 | `(B, 20, 7)` + `(B, 20)` 的 pad mask |
| Diffusion Policy | `(B, 2 obs 步, 2 相机, 3, 256, 256)` → 每帧中心/随机裁 224 | `(B, 2 obs 步, 8)` → MIN_MAX | `(B, 16, 7)` → MIN_MAX |
| SmolVLA | 2 路 256×256 → resize+padding 到 `(B, 2, 3, 512, 512)` | `(B, 32)`（8 维补零到 32）→ MEAN_STD | `(B, 50, 32)`（7 维补零到 32） |

补充：图像从视频解码后是 `uint8`，在数据集里转成 `[0,1]` 的 float；归一化到 ImageNet 均值/方差由各策略的图像预处理完成。`--dataset.use_imagenet_stats=true` 是训练默认项。

**最小验证代码**（换到装了 LeRobot 的环境里跑，确认张量形状）：

```python
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata

meta = LeRobotDatasetMetadata("lerobot/libero")          # 只拉 meta/
print(meta.fps, meta.total_episodes, meta.total_frames, meta.total_tasks)   # 10.0 1693 273465 40
print(meta.camera_keys)                                  # ['observation.images.image', 'observation.images.image2']

ds = LeRobotDataset("lerobot/libero", episodes=[0])       # 只加载第 0 集
item = ds[0]
print({k: tuple(v.shape) for k, v in item.items()})
# 预期能看到 observation.images.image/image2 -> (3, 256, 256)，observation.state -> (8,)，action -> (7,)
# 以及 timestamp / frame_index / episode_index / index / task_index 等簿记字段
```

### 4.4 几个必须知道的实操坑（与 `PLAN.md` §4 对应）

1. **挑子集**：v3 的结构导致 `lerobot-edit-dataset` 切子集在 0.7.0 上报 `KeyError: 'meta/episodes/chunk_index'`。正确做法是训练时传 `--dataset.episodes='[...]'`（只下载/读取这些 episode），episode 列表由 `scripts/list_task_episodes.py` 从 `meta/episodes/*.parquet` 的 `episode_index` + `task_index` 筛出来。**不要手工复制 parquet 文件来「做子集」**，偏移量全是全局的，手工拆一定错。
2. **怎么知道「某任务」对应哪些 episode**（已在 `lerobot/libero` 实测，2026-12-18）：`meta/tasks.parquet` 的索引列是任务文本、唯一列是 `task_index`（全局编号）；`meta/episodes/*.parquet` 里**没有**任务列，episode → task 的映射要从 `data/*.parquet` 的 `episode_index` + `task_index` 列取（每个 episode 一个任务）。`scripts/list_task_episodes.py` 已按这个 schema 实现，**用 `--task "<任务文本>"` 匹配**，不要想当然用 `--task-id 0`。
   - 全局 `task_index` 按套件分块：`0–9 = libero_10`、`10–19 = libero_goal`、`20–29 = libero_object`、`30–39 = libero_spatial`。因此锚任务 A（alphabet soup, object）的全局 `task_index` 是 **24**，锚任务 B（alphabet soup + tomato sauce, long）是 **5**；实测 episode 数分别为 44 和 33，与 `PLAN.md` 一致。
   - **全局 `task_index` ≠ `lerobot-eval --env.task_ids`**：后者是套件内序号（LIBERO benchmark 的 `get_task_names()` 顺序），两个锚任务的 `--env.task_ids` 都是 `[0]`；同一套编号不能混用。
   - 拿不到 `meta/episodes` 里的任务列时，别自己复制 parquet 或手改 `task_index`——偏移量是全局帧序号，改了就错位。
3. **视频解码依赖**：AV1 编码的 mp4 需要 `torchcodec`（首选）或 `pyav`；没有解码后端会直接报错或极慢。训练参数 `--dataset.video_backend=torchcodec`。
4. **归一化的「全量统计量」问题**：`meta/stats.json` 来自 40 个任务，子集训练仍沿用（这是 LeRobot 的默认行为），并非泄漏，但要在报告里写明口径；比较 ACT/DP/消融组时三者都同口径，可横向比。
5. **时间戳是合成的**：`timestamp = frame_index / fps`，不代表真实采集耗时；也不要指望它做多机同步。
6. **v3 与 v2.1 不兼容**：旧代码/旧教程读 v2.1 格式，v3 加载器不认，反之亦然。版本固定为 LeRobot v0.7.x + `codebase_version=v3.0`。

---

## 5. 评测、统计与失败分析

### 5.1 评测循环

`lerobot-eval` 做的是 §2.3 的循环：`env.reset()` 选初始状态 → 每步 `obs = env.observe()` → `action = policy.select_action(obs)`（策略若缓存了动作块，此时只出队一个动作）→ `env.step(action)` → 记录成功/步数/延迟。`--eval.batch_size` 个环境向量化并行；`--env.max_parallel_tasks` 控制同时 spawn 的任务进程数。

**口径**（完整表格见 `PROTOCOL.md` §2）：
- `--env.init_states=true`，固定 `--seed=1000`，同一套件内所有策略共享同一批初始状态；
- 必须显式 `--env.observation_height=256 --env.observation_width=256`。不写不会报错，但默认 360×360 渲染再进策略会把分布搞错位，成功率莫名下降；
- 最终每策略 10 集/任务 × 40 任务 = **400 集**（LeRobot 官方推荐口径），两个锚任务加跑到 50 集/任务；快速迭代用 2 集/任务（80 集）。

### 5.2 成功率与 Wilson 置信区间

- 指标就一个：**成功率 = 成功回合数 / 总回合数**。
- 但 10 集里成功 9 次，真成功率不可能是「90% 确定」——样本太小。LeRobot 用 **Wilson 95% 置信区间**（二项分布的区间估计，`pc_success_ci95`），对极端比例和小样本比正态近似稳。官方文档给的例子：10 集成功 9 次 → 区间约 **60%–98%**；400 集总体 80% → 约 **76%–84%**。
- 读法：**两策略的 CI 重叠 = 本次数据不足以说明有差异**；要下「谁更好」的结论需要多得多的回合或多种子。本仓库的消融是单训练种子 + 50 集，CI 很宽（约 ±9–13 个百分点），只能看趋势。
- 报告惯例：每个数字写成 `成功率 [CI 下限, CI 上限]`，并在 `RESULTS.md` 的「口径偏差」里注明实际使用的种子、集数和是否复用初始状态。

### 5.3 子步骤成功率（`subgoal_predicates.py`）

LIBERO 原生的 success 只在任务完成瞬间变 True。但工业界关心「失败在哪一步」——是没抓起来，还是抓了放不进去。做法：在评测循环的每一步读取 robosuite 的仿真状态（物体位姿、夹爪开合），用启发式 predicate 判定阶段是否达成，输出 `subgoal_events.jsonl`：

| 阶段 | 初版 predicate（待 `libero_object` task 0 校准后写死进 `PROTOCOL.md`） |
|---|---|
| `grasp` | 目标物体 z 坐标比初始位置高 ≥ 3cm |
| `place` | 目标物体 xy 进入目标容器中心半径阈值内 |
| `release` | 夹爪开度 > 阈值（张开） |
| `done` | 环境 `success == True` |

**声明**：这是基于位姿的启发式近似，不是官方标注；阈值要在锚任务上校准后冻结，只用于**同口径下的相对比较**。

### 5.4 失败分类（人工看视频，6 类互斥）

`FAILURES.md` 定义：① `grasp_miss` 空抓/滑脱 ② `wrong_object` 抓错物体 ③ `collision` 碰撞/碰倒 ④ `place_miss` 放置偏移/未入容器/未松开 ⑤ `timeout` 超时 ⑥ `other`。每策略每套件抽 10–15 个失败回合，统计占比画堆叠柱状图，留 3 段代表视频。**为什么要做**：求职 JD 里「失败 Case 归因」「数据闭环」问的就是这个——能从失败分布推出「下一步该补什么数据/改什么模块」。

### 5.5 延迟与显存（部署视角）

每个策略额外记录：每步动作推理延迟（ms，batch=1）、峰值显存、训练 GPU 小时、成功回合的平均步数。这组数字是三个模型最直观的工程对比：ACT ~1 次前向；DP 重规划时 ~100 次 U-Net 前向；SmolVLA 是 VLM 前向 + 10 步 flow matching。

---

## 6. 术语表（面试可直接用）

| 术语 | 解释 |
|---|---|
| 行为克隆（BC） | 把示教当作监督信号直接回归动作；无奖励、无探索 |
| 协变量偏移 | 训练只覆盖示教状态分布，推理时自身误差把状态带出该分布，误差累积 |
| Action chunk（动作块） | 一次预测未来 k 步动作再执行，减少决策频率、提升连贯性 |
| Receding horizon（滚动时域） | 预测 k 步、只执行前 n 步、用新观测重规划 |
| Temporal ensembling | 每次只执行 1 步，把多个重叠 chunk 的预测按指数权重平均 |
| CVAE | 条件变分自编码器；ACT 用隐变量 z 吸收示教的多模态性，推理取 z=0 |
| DDPM | 去噪扩散概率模型；DP 用它在观测条件下从噪声还原动作轨迹（训练 100 步） |
| Flow matching | 连续归一化流速度场回归；SmolVLA 的动作生成目标，推理积分约 10 步 |
| VLA | Vision-Language-Action，读图像+语言输出动作的模型 |
| LoRA | 冻结主干、只训低秩适配器的参数高效微调（OpenVLA-OFT 用） |
| Proprioception | 本体感觉，机器人自身状态（末端位姿、夹爪开合） |
| 末端执行器（EEF） | 机械臂末端（这里是夹爪）；`eef_pos` 即末端位置 |
| 轴角（axis-angle） | 用三维向量表示旋转（方向为转轴、模长为转角）；LIBERO 的姿态表示 |
| OSC_POSE | robosuite 的末端操作空间控制器；LIBERO 用它产生相对位移动作 |
| Init states | LIBERO 每任务预存的 50 个初始状态；评测时固定它们保证可比 |
| Hard / soft reset | 每回合彻底重建仿真 / 仅快速重置；后者快但结果非逐位一致 |
| Wilson CI | 二项比例的置信区间，小样本/极端比例下比正态近似可靠 |
| Sim2real | 仿真到真机的迁移差距 |
| Asynchronous inference | 推理与执行解耦（SmolVLA 支持），降低响应延迟 |
| 灾难性遗忘 | 学新任务忘旧任务；LIBERO 原本为「终身学习」设计的背景概念 |

---

## 7. 读完自检（能在 30 秒内答出，就说明可以开工/面试了）

1. ACT 的 `chunk_size` 和 `n_action_steps` 分别是什么含义？本仓库取多少？为什么不是越大越好？
2. 为什么 Diffusion Policy 的归一化用 MIN_MAX，而 ACT 用 MEAN_STD？两者能直接比吗？
3. SmolVLA 的 `--policy.type=smolvla --load_vlm_weights=true` 和 `--policy.path=lerobot/smolvla_base` 差别是什么？为什么 4090 上只能 bs 8–16？
4. `meta/episodes` 里的 `dataset_from_index` / `to_index` 和 `videos/.../from_timestamp` 分别解决什么问题？为什么不能只看文件名？
5. 为什么评测要 `--env.init_states=true` 加固定 seed？`hard_reset=false` 什么时候可以用？
6. 10 集里成功 9 集，Wilson CI 大概是多少？CI 重叠意味着什么？
7. 子步骤成功率为什么必须写 predicate？它的局限是什么？
8. `timestamp` 为什么必须是 0.1 的倍数？

---

## 8. 参考

- LIBERO：<https://github.com/Lifelong-Robot-Learning/LIBERO>（arXiv:2306.03310）
- LeRobot LIBERO 文档（数据集、评测、训练命令）：<https://huggingface.co/docs/lerobot/en/libero>
- LeRobot 数据集 v3 格式：<https://huggingface.co/blog/lerobot-datasets-v3>；源码文档 `docs/source/lerobot-dataset-v3.mdx`（LeRobot 仓库）
- ACT：<https://arxiv.org/abs/2304.13705>；LeRobot 文档 <https://huggingface.co/docs/lerobot/en/act>
- Diffusion Policy：<https://arxiv.org/abs/2303.04137>；<https://github.com/real-stanford/diffusion_policy>
- SmolVLA：<https://huggingface.co/blog/smolvla>；arXiv:2506.01844；<https://huggingface.co/docs/lerobot/en/smolvla>
- OpenVLA-OFT：<https://github.com/moojink/openvla-oft>
- LeRobot 源码（v0.7.0 策略默认值）：`src/lerobot/policies/{act,diffusion,smolvla}/configuration_*.py`
