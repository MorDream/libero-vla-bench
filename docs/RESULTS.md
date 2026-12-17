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
