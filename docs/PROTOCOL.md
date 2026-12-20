# 评测口径（PROTOCOL）

> 先定死规则再跑，跑完不改口径。任何偏差写进 `RESULTS.md` 的「口径偏差」一节。

## 1. 基准与数据

- 数据：`lerobot/libero`（LeRobot Dataset v3，1693 集 / 4 套件 × 10 任务 / 8 维 state / 7 维 action / 2×256×256 相机）。引用时记录 Hub revision。
- 套件与 CLI 名：`libero_spatial`、`libero_object`、`libero_goal`、`libero_10`（LIBERO-Long）。
- 锚任务（长期固定，不中途更换）：
  - A：`libero_object` task 0，「pick up the alphabet soup and place it in the basket」（44 条示教，280 步上限；套件内 id 0，数据集全局 `task_index` 24）
  - B：`libero_10` task 0，「put both the alphabet soup and the tomato sauce in the basket」（33 条示教，520 步上限；套件内 id 0，数据集全局 `task_index` 5）

## 2. 评测规则

| 项 | 取值 |
|---|---|
| 初始状态 | `--env.init_states=true`（不用随机重置） |
| 观测尺寸 | `--env.observation_height=256 --env.observation_width=256`（必须显式指定） |
| 控制模式 | 默认 `relative`（`--env.control_mode=relative`） |
| 每任务回合数 | 快速迭代：2 集；最终：10 集/任务（400 集/策略）；锚任务加跑到 50 集/任务 |
| batch | ACT/DP：5–10；SmolVLA：1（`--env.max_parallel_tasks=1`） |
| seed | 固定 1000；同套件内所有策略用同一 seed 与同一批初始状态 |
| 成功判定 | 环境原生 `success`（不自定义） |
| 报告 | 成功率 + Wilson 95% CI（`pc_success_ci95`）；两策略 CI 重叠即视为「本数据未显示差异」 |
| 附加记录 | 成功回合步数均值（steps-to-success）、每 action 推理延迟（ms）、峰值显存、训练 GPU 小时 |

## 3. 子步骤成功率（启发式，仅锚任务）

LIBERO 原生只输出最终成功/失败。子步骤由 `scripts/subgoal_predicates.py` 在 eval 循环中读取仿真状态判定并写 `subgoal_events.jsonl`：

| 阶段 | predicate（初版，待校准后固定并写回本表） |
|---|---|
| grasp | 目标物体 z 高于初始位置 ≥ 0.03 m |
| place | 目标物体 xy 进入目标容器半径阈值内（阈值按锚任务标定） |
| release | 夹爪开度 > 阈值（张开） |
| done | 环境 success == True |

声明：predicate 是基于关节/物体位姿的启发式近似，不是官方标注；仅用于同口径下的相对比较。

## 4. 失败分类（人工看视频打标，6 类互斥）

1. `grasp_miss` 空抓 / 滑脱
2. `wrong_object` 抓错物体
3. `collision` 运动碰撞 / 碰倒其他物体
4. `place_miss` 放置偏移 / 未入容器 / 未松开
5. `timeout` 步数耗尽未完成
6. `other` 其他（附一句说明）

抽样：每策略每套件抽 10–15 个失败回合；记录每类占比（堆叠柱状图）与 3 段代表视频（GitHub Release 链接）。

## 5. 数据量消融

- 任务：`libero_object` task 0（44 条示教），按 seed 0 固定抽样，子集嵌套：10 ⊂ 25 ⊂ 44。
- 组：{10, 25, 44} × {ACT, Diffusion Policy}，共 6 组。
- 步数、batch、seed 与主运行一致（同算力口径）；子集 episode 列表写入 `results/raw/episodes_obj0_n{10,25,44}.json`（`scripts/make_ablation_subsets.py` 用 seed 0 打乱 44 集后取前 10 / 前 25，保证嵌套）。
- 训练配置：ACT 260k 步 / bs 16 / chunk 20 / n_action 20 / seed 1000；DP 150k 步 / bs 16 / horizon 16 / n_action 8 / crop 224 / seed 1000；`SAVE_FREQ=50000`（只为省盘，不改变训练口径）。评测同锚任务 A：50 集、`init_states=true`、256×256、seed 1000、bs 5；DP 评测两档去噪步数（100 默认 + 10 加速）。执行：`scripts/run_ablation.sh`（可重入，状态见 `logs/ablation/status.tsv`）。
- 声明：单训练种子 + 50 集评测，CI 很宽，只作趋势。

## 6. 不可比边界（写进任何对外数字）

- SmolVLA 在 4090 上缩小批量（bs 8–16 vs 官方 64），步数 40–60k vs 官方 100k —— 不构成对论文的复现宣告，只报告本口径下的实测值。
- ACT/DP 归一化统计量沿用全 40 任务（数据集的默认行为），非单任务子集统计。
- 参考数字（论文/社区）不进主表正文对比，只作脚注。
