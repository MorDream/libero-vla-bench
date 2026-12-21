# AgiBot World（Beta task_327）· ACT 复现

> 跨数据集验证：把 LIBERO 上的 ACT 复现迁移到真实机器人数据集 **AgiBot World Beta**（智元机器人 G1，双臂灵巧操作）。
> 数据：`task_327`（Pickup items in the supermarket），209 集 / 257,260 帧 / 30 fps。
> 评测：真实机器人数据没有可用的闭环仿真环境，因此采用**留出集离线评测（teacher-forced 动作预测误差）**，不报告仿真成功率。

## 1. 为什么选 task_327

- 社区使用最广的 AgiBot World 任务（"Pickup items in the supermarket"，在水果架与购物车塑料袋之间反复 **Pick / Place** 黄瓜、番茄、玉米，单集约 43 s，包含 ~6 个子步骤）。
- 已有 LeRobot 格式转换（ModelScope `amap_cvlab/AgiBotWorld-Beta_Lerobot_v2` 的 `task_327.tar.gz`），且转换里自带 **224×224 h264 压缩版三相机**（`head` / `hand_left` / `hand_right`），正好匹配 ACT 的输入，不需要自己重编码视频。

## 2. 数据获取（服务器，2026-12-21）

```bash
# 流式下载 18.9 GB 压缩包，只落盘需要的成员（meta + data + 三路 compress 视频）
curl -sS -L "https://www.modelscope.cn/api/v1/datasets/amap_cvlab/AgiBotWorld-Beta_Lerobot_v2/repo?Revision=master&FilePath=task_327.tar.gz" \
  | tar xzf - -C /root/gpufree-data/datasets/agibot/task_327_raw --wildcards \
      'task_327/meta/*' 'task_327/data/*' \
      'task_327/videos/*/observation.images.head_compress/*' \
      'task_327/videos/*/observation.images.hand_left_compress/*' \
      'task_327/videos/*/observation.images.hand_right_compress/*'
```

- 实测：**10 min 40 s**（17:43:22 → 17:54:02，约 30 MB/s）；落盘 654 MB（parquet 92 MB + meta 4.5 MB + 627 个 mp4 557 MB）。
- 备选源对比：hf-mirror 限速 ~150 KB/s（18.9 GB 要 30+ h）；ModelScope 官方的 `agibot_world_beta` 是 48 GB 起的大 tar 包、还要自己写转换，故未用。
- 原始数据 209 集、257,260 帧、30 fps，每集 910–1439 帧（均值 ~1231 帧 ≈ 41 s）。

## 3. 特征定义（重组后）

原始 v2.1 的字段是按传感器拆开的多列（`observation.states.*` / `actions.*`），需重组成 LeRobot 标准的 `observation.state` / `action`。`scripts/prepare_agibot_task327.py` 中的固定顺序（与 AgiBot/GR00T 的 modality 口径一致，去掉了 14 维关节角与机器人基座位姿）：

| 维度 | `observation.state` (20) | 来源 |
|---|---|---|
| 0:3 / 3:6 | 左 / 右 末端位置 xyz | `observation.states.end.position` (2×3) |
| 6:10 / 10:14 | 左 / 右 末端四元数 | `observation.states.end.orientation` (2×4) |
| 14 / 15 | 左 / 右 夹爪开合 | `observation.states.effector.position` (2) |
| 16:18 | 腰部 | `observation.states.waist.position` (2) |
| 18:20 | 头部 | `observation.states.head.position` (2) |

| 维度 | `action` (22) | 来源 |
|---|---|---|
| 0:3 / 3:6 | 左 / 右 末端位置 xyz | `actions.end.position` (2×3) |
| 6:10 / 10:14 | 左 / 右 末端四元数 | `actions.end.orientation` (2×4) |
| 14 / 15 | 左 / 右 夹爪 | `actions.effector.position` (2) |
| 16:18 | 腰部 | `actions.waist.position` (2) |
| 18:20 | 头部 | `actions.head.position` (2) |
| 20:22 | 底盘速度 | `actions.robot.velocity` (2) |

相机（全部 224×224，h264，30 fps）：

| 特征名 | 来源 | 说明 |
|---|---|---|
| `observation.images.head` | `observation.images.head_compress` | 头部主视角（第三人称） |
| `observation.images.hand_left` | `observation.images.hand_left_compress` | 左手腕相机 |
| `observation.images.hand_right` | `observation.images.hand_right_compress` | 右手腕相机 |

> 动作是**绝对末端位姿**（非相对增量），因此动作维度上的 L1 误差可读作"到目标的偏差"。

## 4. 数据重建与格式转换

```bash
# 1) raw v2.1 -> 干净 v2.1（obs.state 20D / action 22D / 3 相机）
python scripts/prepare_agibot_task327.py <raw>/task_327 <v21>
# 2) v2.1 -> v3.0（LeRobot 0.7.0 内置转换器；videos 由 ffmpeg concat stream-copy 合并）
python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=agibot/task_327 --root=<v21> --push-to-hub=false
# 3) 重命名为 task_327_v30
```

- 一键脚本：`scripts/build_agibot_dataset.sh`（实测全程 17:54:46 → 17:55:37，约 51 s）。
- 产物 `task_327_v30`：587 MB；257,260 帧 / 209 集；`observation.state (20,)`、`action (22,)`、3×(3,224,224) 图像（0–1 float32）。
- 验证：`LeRobotDataset("agibot/task_327", root=...)` 0.5 s 加载；`__getitems__(8 帧)` 0.12 s。

## 5. 划分与评测协议（离线）

- **划分**：`scripts/make_agibot_split.py`，seed 0 打乱 209 集，**179 训练 / 30 留出**（留出序号：17, 26, 29, 32, 43, 44, 46, 51, 58, 71, 93, 97, 100, 104, 118, 134, 144, 152, 159, 160, 164, 169, 178, 183, 184, 187, 188, 192, 195, 207）。划分写入 `results/raw/agibot_task327_split.json`。
- **评测脚本**：`scripts/eval_agibot_offline.py`（teacher-forced，单遍无自回归状态更新）
  - 在 30 个留出集的每 `stride=5` 帧取锚点 t；输入三相机 + state（即模型训练时的同一观测），令 `policy.predict_action_chunk` 输出长度 50 的动作块（反归一化回真实动作空间）。动作块对应真实未来 `action[t : t+50]`。
  - 指标：`k=0`（首步）与全 horizon 的 **L1 / MSE**（22 维整体），逐维与分组（左/右臂位置、四元数、夹爪、腰、头、底盘速度）L1，per-horizon L1 曲线（k=0..49），按 Pick/Place 子步骤（`episodes.jsonl` 的 `action_config`）分组 L1，以及逐（留出）集汇总。
  - 基线：persistence（把上一帧 GT 动作原样当预测），用于判断模型是否真的学到未来动作。
- **口径限制**：无仿真闭环 → 只能给离线动作误差，不能给"任务成功率"；与 LIBERO 的成功率不可横向比较。

## 6. 训练配置（ACT）

| 项 | 值 |
|---|---|
| policy | `act`，51.6M 参数（ResNet18×3 预训练 backbone + ViT 编码器/解码器）+ CVAE |
| 输入 | 3×(224,224,3) RGB（0–1）+ `observation.state` 20D |
| 输出 | `action` 22D |
| 数据 | 179 集（220,047 帧），30 fps，`--dataset.episodes` 训练子集 |
| batch / steps | bs 16 / **100,000** 步（save_freq 25,000） |
| chunk / n_action_steps | 50 / 25（30 Hz 下 1.67 s horizon，执行一半后重规划） |
| 优化器 | LeRobot ACT 默认（AdamW，lr 1e-5，wd 1e-4，cosine，warmup 1k） |
| seed | 1000 |
| dataloader | `num_workers=16`、`prefetch_factor=4`、video_backend=torchcodec |
| 硬件 | 单张 RTX 4090 24GB |

> 工程说明：默认 `num_workers=4` 时数据加载 0.28 s/步而 GPU 更新只要 0.05 s/步（3 step/s）；调到 16 worker 后 `data_s≈0.004`、瓶颈变为 GPU 更新（0.113 s/步，约 8–9 step/s）。spawn 启动 16 个 worker 约需 2 分钟。
> 归一化 stats 来自整个 209 集数据集的统计（含 30 个留出集的少量贡献）；这是 LeRobot 的默认行为（与 LIBERO 锚任务时一致），对离线对比的影响可忽略。

## 7. 结果（待填）

（训练完成后由 `scripts/eval_agibot_offline.py` 产出 `results/raw/agibot_act_offline_eval.json` 并回填）

## 8. 复现命令

```bash
# 服务器上（已激活 conda env: libero）
cd /root/gpufree-data/code/libero-vla-bench

# 训练（179 集）
EPISODES=$(python -c "import json;print(json.dumps(json.load(open('results/raw/agibot_task327_split.json'))['train']))")
EPISODES="$EPISODES" STEPS=100000 SAVE_FREQ=25000 CHUNK_SIZE=50 N_ACTION_STEPS=25 NUM_WORKERS=16 \
  OUT=outputs/train/act_agibot_task327 bash scripts/train_act_agibot.sh

# 离线评测（30 集留出）
/root/gpufree-data/envs/libero/bin/python scripts/eval_agibot_offline.py \
  --ckpt outputs/train/act_agibot_task327/checkpoints/last/pretrained_model \
  --root /root/gpufree-data/datasets/agibot/task_327_v30 \
  --split results/raw/agibot_task327_split.json \
  --actions-json /root/gpufree-data/datasets/agibot/task_327_action_config.json \
  --stride 5 --batch 16 \
  --out results/raw/agibot_act_offline_eval.json
```
