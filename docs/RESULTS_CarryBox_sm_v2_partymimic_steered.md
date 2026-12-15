# CarryBox_sm_v2_partymimic_steered 复现与评测结果

- **代码分支**：`v2-speed-opt`（含 `done_taus` 稀疏延迟 BPTT 修复 + `sugar_il` 向量化 DataLoader/EMA 优化 + PartyMimic 移植项 1/2/4）
- **核心改动（移植自 `v3-carrybox-unified` 的项 1 / 2 / 4，排除项 3 额外 DR/延迟及机载感知模块）**：
  1. **项 1（数据）**：`CarryBoxUnified_Steered` 340 条物理可行全能数据集（`train=256 / val=52 / test=32`），涵盖曲线接近、±55°~±180° 原地转向、每条轨迹 4 段零速站立段及无滑移 V 型托掌。
  2. **项 2（PartyMimic 架构 + 速度优化）**：`0.625` 4-substep 梯形可微世界模型 + `term_head` + `EncDec (2048-1024-512-256)` 双流 Actor + `Muon` 优化器 + `Polyak EMA 0.995` + on-manifold λ-return Critic + 500 轮后崩溃防护，并保留 Stage 8E 平放塑形（`obj_level_weight`, `soft_place_weight`）、稀疏 `done_taus` 延迟 BPTT 与 Generator `batch_size=1024` 向量化加速。
  3. **项 4（直立完赛门控）**：Rollout / `init_pool` / sim2sim 全链路直立门控（`pelvis_z >= 0.58 m`, `proj_grav_z <= -0.90`）+ 末端零速衰减 + `0.999` 分位数归一化。
- **服务器输出目录**：`xiaoji-server:/home/xiaoji/users/test/SUGAR/fusion/outputs/CarryBox_sm_v2_partymimic_steered/`
- **启动脚本**：`scripts/server/run_v2_partymimic_steered.sh`

## 各阶段训练耗时与关键指标（对比 v1）

| 阶段 | v1 (`unified_v1`) 耗时 | **v2 (`partymimic_steered`) 耗时** | 加速比 | v2 关键指标 |
| :--- | :---: | :---: | :---: | :--- |
| Stage 0 数据生成 | — | **23.6 min** | — | `train=256 / val=52 / test=32`（340 条） |
| Stage 1 Refiner | 20.7 h (5000 iters) | **2.8 h** (1000 iters) | **7.4×** | `wm_pos=1.3 mm`, `wm_obj=2.0 mm`, `img_ret=12.74` |
| Stage 2 Rollout | — | ~15 min | — | 1,071 条直立达标轨迹，放箱 `median=5.0 mm`, `p90=8.8 mm`, `max=4.46 cm` |
| Stage 3 Tracker | 17.7 h (4000 iters) | **4.5 h** (1500 iters) | **3.9×** | `wm_pos=1.2 mm`, `wm_obj=1.5 mm`, `t0_succ=0.92`, `v_loss=0.0311`, `bc w=0.00` |
| Stage 4 HER 打包 | — | ~10 min | — | 18,168 条直立门控片段 → `il_dataset_her_54d_v2`（`0.999` 分位归一化） |
| Stage 5 Generator | 19.9 h (200 ep, bs=256) | **5.15 h** (151 ep, bs=1024) | **3.9×** | `2m04s/ep`, `9.4 it/s`, 最终 `epoch=0150-val_loss=0.0079` |
| **三大核心阶段合计** | **58.3 h** | **12.5 h** | **4.7×** | — |

## 500 Hz MuJoCo 验收结果

### 1. Refiner 未见测试集开环跟踪（`ckpts/refiner.pt`）

| 场景 | 放箱误差 | 落地箱体倾角 | 录制视频 |
| :--- | :---: | :---: | :--- |
| Unseen Straight (`data_000`) | **0.54 cm** | **0.0°** | `videos/refiner_v2_pm_straight_data_000.mp4` |
| Unseen Turn-in-Place (`data_028`) | **0.43 cm** | **0.0°** | `videos/refiner_v2_pm_turn_data_028.mp4` |

### 2. Generator + Tracker 全三阶段闭环评测（11/11 = 100% 通过）

评测权重：`ckpts/tracker.pt` + `ckpts/generator_54d_v2.ckpt`（500 Hz MuJoCo 物理仿真，零外挂作弊）。

| 套件 | 测试场景 | 举起 / 重拾 | 锁定完赛 | 摔倒 | 终态骨盆高 | 放箱倾角 | 放箱误差 | 对比 v1 / 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A1** | Unseen 直线 (`data_000`) | `True` (0.65 m, 搬运倾角 5.3°) | `True` | `False` | 0.736 m | 0.0° | **14.9 cm** | 视频 `v2pm_A1_straight.mp4` |
| **A2** | Unseen 曲线绕行 (`data_014`) | `True` (0.66 m, 搬运倾角 8.4°) | `True` | `False` | 0.738 m | 0.0° | **9.1 cm** | 视频 `v2pm_A2_curved.mp4` |
| **A3** | Unseen 原地转向 (`data_028`) | `True` (0.65 m, 搬运倾角 10.8°) | `True` | `False` | 0.739 m | 0.0° | **3.3 cm** | 视频 `v2pm_A3_turn.mp4` |
| **B1** | 零速站立起步：直线 (`1.2m → 2.6m`) | `True` (0.66 m) | `True` | `False` | 0.736 m | 0.0° | **13.1 cm** | v1 零参考冷启动易失稳 |
| **B2** | 零速站立起步：斜向目标 (`+0.45m Y`) | `True` (0.65 m, 搬运倾角 6.8°) | `True` | `False` | 0.734 m | 0.0° | **15.3 cm** | 无参考轨迹直接斜向搬放 |
| **B3** | 零速站立起步：箱子偏转 `+20°` | `True` (0.65 m, 搬运倾角 5.6°) | `True` | `False` | 0.734 m | 0.0° | **6.8 cm** | **v1 摔倒 → v2 通过**，视频 `v2pm_B3_rot20.mp4` |
| **B4** | 零速站立起步：箱子偏转 `+45°` | `True` (0.65 m, 搬运倾角 5.8°) | `True` | `False` | 0.735 m | 0.0° | **8.0 cm** | **v1 摔倒 → v2 通过**，视频 `v2pm_B4_rot45.mp4` |
| **B5** | 零速站立起步：远距侧移 (`2.0m,+0.4m → 3.2m,-0.2m`) | `True` (0.66 m) | `True` | `False` | 0.736 m | 0.0° | **0.9 cm** | 极高精度零速长距离搬放 |
| **B6** | 零速站立起步：箱子偏转 `+90°` | `True` (0.67 m) | `True` | `False` | 0.737 m | — | **3.5 cm** | 90° 大角度偏转仍精准完赛 |
| **C1** | 搬运中途打飞箱子 `+1.00m` (`knock@479`) | `repick=True` (`@856`, 0.67 m) | `True` | `False` | 0.735 m | — | **4.1 cm** | 自主重新找回并精准放位，视频 `v2pm_C1_knock1m.mp4` |
| **C2** | 搬运中途近距离打落 `+0.45m` (`knock@479`) | `repick=True` (`@770`, 0.65 m) | `True` | `False` | 0.735 m | — | **29.6 cm** | **v1 绊倒摔跤 → v2 零摔倒重拾并直立完赛** |

## 最终权重（服务器 `outputs/CarryBox_sm_v2_partymimic_steered/ckpts/`）

- `refiner.pt`（155 MB）
- `tracker.pt`（136 MB）
- `generator_54d_v2.ckpt`（64 MB，`epoch=0150-val_loss=0.0079`）
