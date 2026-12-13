# CarryBox_sm_unified_v1 复现结果（CarryBoxUnified 数据集 × SuperMimic 架构）

- 数据集：SUGAR-main `CarryBoxUnified`（154 条），经 `scripts/sugar_rl/convert_carrybox_unified_to_fusion.py` 转换
  - 训练：`data/CarryBoxUnified_Fusion_Train`（train+val，140 条）
  - 留出测试：`data/CarryBoxUnified_Fusion_Test`（原 data_140~153，14 条，训练全程未使用）
- 箱体：0.34 × 0.30 × 0.28 m，0.75 kg；35 刚体 FK 校验误差 0.00 mm
- 服务器：xiaoji-server，输出目录 `outputs/CarryBox_sm_unified_v1/`

## 各阶段结果

| 阶段 | 脚本 | 轮次 | 关键指标 |
| :--- | :--- | :--- | :--- |
| Stage 1 Refiner | `run_stage1_refiner.sh`（`TORSO_SWAY_WEIGHT=0.05`） | 5000 | sim_rew 0.132, wm_pos 5.5 mm, wm_obj 3.1 mm, t0_succ 0.95~1.00 |
| Stage 2 Rollout | `run_stage2_refiner_rollout.sh` | — | 1018/1024 通过 (99.4%)，放箱误差 median 2.83 cm / max 5.68 cm |
| Stage 3 Tracker | `run_stage3_tracker.sh`（`RL_ITERS=4001`） | 4000 | img_ret 8.57, wm_obj 5.4 mm, t0_succ 0.67~0.91 |
| Stage 8D Tracker 微调 | `run_stage8d_tracker_ft.sh` | 600 | img_ret 9.00, wm_obj 5.0 mm, t0_succ 0.76 |
| Stage 8E 柔顺平放微调 | `run_stage8e_softplace_ft.sh`（`obj_level=1.2, soft_place=1.0`） | 800 | sim_rew 0.132, img_ret 9.36, wm_obj 4.8 mm, t0_succ 0.93 |
| Stage 4+8B Generator | `run_stage4_5_her_54d_generator.sh` | 200 | 11847 条 HER 样本；val_loss 最低 0.0062 (ep180)，最终 0.0063 (ep200) |

## 500 Hz MuJoCo 验收

Tracker 开环回放（`tracker_stand_ft.pt`）：

| 数据 | 存活率 | 放箱误差中位数 |
| :--- | :---: | :---: |
| rl_dataset（20 条） | 100% | 7.02 cm |
| 原始 Test（14 条，未经 Refiner） | 78.6% | 33.5 cm |

Generator + Tracker 闭环，14 条留出测试集 × seed 0 对比（Stage 8D vs Stage 8E + 平掌 `condim=4`）：

| 指标 | Stage 8D + `condim=3`（旧） | **Stage 8E + `condim=4`（最终）** |
| :--- | :---: | :---: |
| no_fall_rate | 92.9% (13/14) | **100.0% (14/14)** |
| lift_rate | 100.0% (14/14) | **100.0% (14/14)** |
| settle_rate | 100.0% (14/14) | **100.0% (14/14)** |
| latch_rate | 100.0% (14/14) | **100.0% (14/14)** |
| 放箱误差中位数 (p2) | 9.95 cm | **8.95 cm** |
| 放后关节速度 (p3) | 0.145 rad/s | **0.091 rad/s** |
| 搬运躯干俯仰 RMS (p5) | 0.725 rad/s | **0.630 rad/s** |
| 块边界/块内跳变比 (p1) | 1.039 | **1.001** |
| 死锁率 | 0% | **0%** |
| data_145 起抱低头 / 放箱前倾 / 落速 | 18.4° / 27.3° / -1.357 m/s | **8.4° / 6.8° / -0.645 m/s（误差 1.8 cm）** |

说明：旧 DiPLO 基线是在另一套数据和 4 clips × 2 seeds 条件下测的，与上表不是同条件对比，只能作参考。

## 最终权重（服务器 `outputs/CarryBox_sm_unified_v1/ckpts/`）

- `refiner.pt`、`tracker.pt`、`tracker_stand_ft.pt`、**`tracker_softplace_ft.pt`（Stage 8E 最终推荐）**、`generator_54d_prec_ft.ckpt`（ep200）
- val_loss 最低的检查点：`logs/generator_54d_prec_from_scratch/checkpoints/epoch=0180-val_loss=0.0062.ckpt`
