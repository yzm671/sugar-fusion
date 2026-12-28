# Unitree G1 EDU (29-DoF) SUGAR v3.5b 实机 Sim2Real 部署操作手册

> **文档定位**：本手册面向**实机部署控制主机 / 机载 Jetson Orin NX（PC2）/ 协作部署代理**，提供从代码拉取、自校验打包、传感器空测、龙门架悬空测试、在线标定、落地站立延迟体检、无障碍搬箱（`R1~R6`）到软障碍避障（`B1~B3`）以及后续 `v3.5c` 延迟微调权重无缝热替换的**完整端到端 SOP**。
>
> **基线代码与权重版本**：分支 `v2-speed-opt`；**`sim2real/models/v35b_onnx/tracker.onnx` 已热替换为 `v3.5c` 延迟 DR 微调版**（`0/20/40 ms` 动作延迟 + `40/60 ms` 相机延迟 @ 25 Hz ZOH，SHA256 `9683697b...16f231`，零改动兼容原冻结 `Generator`）。Round 9~10 已在原生 `unitree_sdk2py 1.0.1 + cyclonedds 0.10.2` 双进程 Sim2Sim 完成全面收口（离线 9/9 PASS、`S1 3/3`、`S2 3/3`、`S4 4/5`、`S5 10/10`、Round 10 手动启停 `3/3`；`v3.5c` A/B 多延迟 `0~40 ms` 通关率 `8/8 (100%)`，实景噪声 `S1@30ms` 落点 `8.4 cm / 0.3°`、`S4@12ms` 落点 `7.7 cm / 1.1°` 零碰撞，详见 [TEST_RESULTS_REPORT.md](./TEST_RESULTS_REPORT.md) Section 13~20）。
>
> **严禁跳步**：本文档阶段 0 → 阶段 5 必须**按顺序逐级解锁**；任一门禁未通过时严禁进入下一阶段。

---

## 0. 实机硬件规格与标定基准（严禁私自改参）

所有实机代码与默认配置文件 [sim2real/configs/g1edu_u2_v6_v35b.yaml](../sim2real/configs/g1edu_u2_v6_v35b.yaml) 均严格对齐以下实验室实机标定基准：

| 子系统 | 实机规格与标定约定 | 对应配置 / 代码位置 |
| :--- | :--- | :--- |
| **机器人本体** | Unitree G1 EDU (`G1edu-U2`, 29-DoF)，`expected_mode_machine = 5`，`expected_mode_pr = 0`，DDS `domain_id = 0`，网卡 `eth0` | `g1edu_u2_v6_v35b.yaml` `robot` |
| **机载算力 (PC2)** | Jetson Orin NX 16 GB，Python `3.8.10`（`~/fusion-venv`）或相机环境 `g1-sdk311`，TensorRT `8.5.2.2`，**零 PyTorch 运行时** | `INV-01`、`orin_check.py` |
| **头部深度相机** | 35° 刚性支架固连在 `torso_link`；Orbbec Gemini 335 接 G1 **6 号 USB 3.2 口**，固件 `1.4.60`，VID:PID `2bc5:0800`；**按序列号选设备，严禁写死 `/dev/videoN`**；`pyorbbecsdk2==2.1.3`（V4L2），彩色 `YUYV` + 深度 `Y16 (1 mm/unit, 0=无效)` 均 `30 fps` 帧同步 + `ob.AlignFilter(COLOR_STREAM)` D2C 对齐（畸变取全 0） | [gemini335_camera.py](../scripts/sim2real/gemini335_camera.py) |
| **相机内参 (D2C)** | `848×480`：`fx=459.826782, fy=460.041077, cx=425.798218, cy=239.922607`（HFOV `85.360°`, VFOV `55.101°`）；`640×480`：`cx=321.798218` 其余相同 | `GEMINI335_D2C_848X480` |
| **相机外参 (`torso_link`)** | 彩色光心在 `torso_link`（`+X` 前、`+Y` 左、`+Z` 上）平移 `pos = (0.101633, 0.0, 0.402900) m`，光轴向下俯仰 `35.0°`（`0.6108652 rad`）；支架微倾误差通过 `c` 键在线标定写入 `sim2real/configs/gemini335_calib.yaml` | `T_TORSO_GEMINI335_COLOR` |
| **激光雷达与里程计** | Livox Mid-360S（IP `192.168.123.120`, `dev_type=35`, 倒装 `inverted_roll_pi=true`）+ `FAST-LIO2` 10 Hz 输出到 `UDP 127.0.0.1:28510`（**原生兼容 PC2 68 字节 `GLIO` `<4sd7d>`，自动做 `R_x(π)` 倒装共轭 + 扣除头部 `+0.41618 m` 杆臂 `URDF_MID360_POS_TORSO` + 地面零点对齐**，不再需要外部中继；同时兼容 56 字节 `<7d>` 与 JSON）；主控内部自动与 50 Hz IMU + 腰部/支撑脚 FK 融合为 50 Hz 6-DoF `T_W_torso` | `FastLioUdpReceiver` |
| **标准搬运纸箱** | `0.34 × 0.30 × 0.28 m`（`+X_box=0.34 m` 长边、`+Y_box=0.30 m` 夹持宽、`H=0.28 m`、`rest_center_z=0.14 m`）；**实机建议配重 `0.5~1.0 kg`** 避免空纸箱被轻微触碰滑走 | `g1edu_u2_v6_v35b.yaml` `box_spec` |

> **若实验室实际纸箱尺寸不同**：上机前实测长×宽×高，修改 [sim2real/configs/g1edu_u2_v6_v35b.yaml](../sim2real/configs/g1edu_u2_v6_v35b.yaml) 中的 `box_spec.dims_xyz_m`（注意第 2 维为双手夹持宽度，建议保持接近 `0.30 m`，范围 `0.26~0.34 m`）与 `box_spec.rest_center_z_m`（箱高的一半）。

---

## 1. 实机 14 条安全铁律与手动键盘操作协议（上电前全员必读）

### 1.1 键盘主控操作流程（`run_real.sh` 默认开启 `--manual_start`，无需额外手柄映射）

> 实机仅保留遥控器 **`L2 + B`** 硬件急停通道，所有常规阶段切换由 PC2 终端单键即时触发（Linux TTY 自动切 `cbreak` 模式，按键 20 ms 内生效，**无需回车确认**；退出前自动恢复终端并清空缓冲，防止误跳龙门架退出确认）：

| 阶段 | 机器人当前状态 | 操作员按键 | 触发条件 / 门禁 | 执行结果 |
| :--- | :--- | :---: | :--- | :--- |
| **1. 悬空整姿** | `PRE_HANGING` | **`Enter`** | 必须满 **2.5 s 柔顺插值（125 步）** 且机身直立（`|Roll| < 15°`、`|Pitch| < 15°`），否则拒绝并提示原因 | 锁定 LIO 电子围栏原点，进入 `GROUND_VERIFY` **50 Hz 闭环站立锁定** |
| **2. 地面标定** | `GROUND_VERIFY` | **`c`**（按需） | 若地面倾角 `< 1.0°` 且高度残差 `< 15 mm` 会自动通过；若支架有偏差则按 `c` | 3 帧中值标定写入 `gemini335_calib.yaml`，通过后进入 `SEARCH_AND_STAND`（保持站立锁定） |
| **3. 启动搬箱** | `SEARCH_AND_STAND` | **`g`** | 纸箱静置 1.5 s、净搬距 `∈ [0.55, 2.50] m` 后终端打印 **`[ARMED]`**；未按 `g` 前**永久保持站立锁定、绝不擅自迈步** | 确认护绳已预松 `40~45 cm` 后按 **`g`** → 启动 `CARRY_ACTIVE` 全流程自主搬运 |
| **4. 中途暂停/续搬** | `CARRY_ACTIVE` / `PAUSED_STAND` | **`p`** 或 **`空格`** | 任意时刻 | 切入 `PAUSED_STAND`（空手回站姿；持箱时双臂 SDK `15..28` 锁死防掉箱）；再按 `p` 恢复搬运 |
| **5. 放箱自动锁站** | `CARRY_ACTIVE` → `SAFE_STAND` | **自动**（再搬按 **`p`**） | 搬箱放稳并站直锁存（`is_latched`） | **自动锁定在 `SAFE_STAND` 50 Hz 闭环站立**（绝不自动进阻尼、绝不擅自开启下一轮）；按 **`p`** 才返回 `SEARCH_AND_STAND` 准备下一箱 |
| **6. 全局阻尼保护** | **任意状态** | **`o`**（或遥控器 **`L2+B`**） | 无条件最高优先级 | **1 帧内永久锁存 `DAMPING_HOLD`**（100 Hz 全 29 关节 `kp=0, kd=8.0`），挂稳龙门架后按 **`Enter`** 保存 `run.npz` 退出 |

### 1.2 实机 14 条硬/软安全铁律

1. **强制进入底层 Debug 模式（防止与运控/手柄抢控制权）**：真机启动发送 `kp > 0` 前，主控自动调用 `MotionSwitcherClient.CheckMode() / ReleaseMode()` 释放内置 `ai` 运控直到确认空模式（Debug 模式），并在收到首帧 `LowState` 时硬校验 `mode_machine == 5`，任一不符**拒绝启动 TX 线程**；全程严禁切回 `SelectMode("ai")` 或调用 `LocoClient.Damp()`，退出或故障时强制维持 **100 Hz 全 29 关节 `kp=0, kd=8.0`** 软阻尼保活，直到人工挂稳吊绳后按 `Enter` 退出（实机严禁加 `--no_exit_prompt`）。
2. **绝不自动进阻尼**：搬运完成（`is_latched`）或软故障（LIO 超时、电机高温软停、超出电子围栏）会切入 **`SAFE_STAND` 50 Hz 闭环站立**，绝不自动断力瘫软；只有人工急停或硬生存故障才锁存纯阻尼。
3. **双通道硬急停 + 看门狗**：终端 **`o`**、遥控器 **`L2 + B`** 1 帧切 `DAMPING_HOLD`；主循环卡顿 `> 120 ms` 或 TX 看门狗 `> 120 ms` 永久锁存 `DAMPING_FAULT`（单向不可逆，恢复后绝不再发 `kp > 0`）。
4. **硬生存保护阈值（`SafetyGuard`, `INV-05`）**：`|Roll| > 45°`、`Pitch < -35°` 或 `> 95°`、关节速度 `|qd| > 28 rad/s`、`LowState Age > 100 ms`、任意 `NaN/Inf`、**电机过温硬停 `≥ 95°C`**、**关节持续堵转硬停**（主动关节 `kp > 10` 且 `|q_cmd - q_meas| > 1.85 rad` 且 `|qd| < 0.25 rad/s` 连续 `25` 步 / `0.50 s`）立即锁存 `DAMPING_FAULT`。
5. **电机温度三级分层保护**：实时读取 `LowState.motor_state[0..28].temperature` 并记入 `run.npz`（`motor_temp_max_c`）：`≥ 75°C` 终端告警、`≥ 85°C` 软停切 `SAFE_STAND`、`≥ 95°C` 硬停切 `DAMPING_FAULT`。
6. **起立接管前倾角与整姿门禁**：`PRE_HANGING` 必须完成 2.5 s（125 步）整姿插值且 `|Roll| < 15°`、`|Pitch| < 15°` 才放行 `Enter` 切入闭环站立，防止手误提前按回车或斜挂时瞬间上力踢飞。
7. **电子围栏与搬距双边界保护**：以 `GROUND_VERIFY` 落地位置为原点设置 LIO 半径 **`3.50 m`** 电子围栏（超界立即软停 `SAFE_STAND`）；`--move_xy` 净位移必须落在 **`[0.55, 2.50] m`**（既防目标重合死锁，也防误输 `9.0 m` 冲出场地）。
8. **龙门架护绳规范（极其重要！）**：
   - **`PRE_HANGING`**：悬空挂在龙门架上，双脚距地 `1~3 cm`；待终端打印 `[READY] PRE_HANGING 2.5s ramp complete!` 后缓慢放绳让双脚平踩地面，确认直立平稳后按 **`Enter`**；
   - **`SEARCH_AND_STAND`**：看到 **`[ARMED]`** 后，**务必先将龙门架护绳预松 `40~45 cm` 再按 `g` 启动搬箱**——既保证下蹲抱箱不被吊绳拉倒，又保证意外失稳时兜底不砸地。
9. **先空场（Stage A），再避障（Stage B）**：必须先 100% 跑通空场 `R1 ~ R6`（`run_real.sh session`，关闭避障），再开启 `--enable_avoidance`（`run_real.sh session-clutter`），且 Stage B 障碍物必须为**空纸箱/泡沫软柱**。
10. **严禁单步并发或跳过单线程环境变量**：运行主控与离线检查时统一设置 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`，防止 ORT / OpenBLAS 抢核导致 50 Hz 控制超时。
11. **黑匣子全量留痕**：每局退出都会自动保存 `logs/sim2real/session_<时间戳>/run.npz`，每次实测后必须先跑 `analyze_run_npz.py` 核对延迟、抖动与最高电机温度后再决定是否进入下一轮。
12. **两机分工**：如 PC2 上运行外置相机守护进程写 SHM（`/dev/shm/fusion-gemini335-1000.v1`），主控用 `--camera_source shm`；若直接由主控独占 Gemini 335 USB，使用 `--camera_source orbbec --camera_serial <序列号>`（切勿同时有两个进程抢占同一个 Orbbec USB 句柄）。
13. **标定文件隔离**：实机做完 `c` 键标定生成的 `sim2real/configs/gemini335_calib.yaml` 仅属于该台物理 G1 的头部支架；只要没拆装支架，后续会话自动加载无需重复标定；如重装支架，删除该 yaml 重新按 `c` 标定。
14. **发现高频晃动立即停测换权重**：若在 `R3` 落地站立即出现肉眼可见的脚踝高频颤抖或 1 Hz 前后俯仰自激，说明真机闭环延迟超出当前零延迟训练权重的安全窗（`~24 ms`），立即按 `o` 结束、回传 `run.npz`，换用服务端 `v3.5c` 延迟 DR 微调权重后再测。

---

## 2. 整机数据流与运行时架构

```text
[Orbbec Gemini 335 30fps D2C] ──(SHM 或直连 orbbec, 带真实曝光时间 cap_ts)──► 独立子进程/后台线程 DepthBoxEstimator (12.5Hz)
                                                                                       │
[Mid-360S + FAST-LIO2] ──(UDP 28510, 10Hz)──► FastLioUdpReceiver ──► 50Hz PoseHistoryBuffer (精确插值 T_W_torso(cap_ts))
                                                     │                                 │
                                                     └────────► 6-DoF SE(3) 延迟补偿 + BoxPoseFusionFSM (世界系去拖尾 EMA / 双掌FK锁死 / 空夹塌陷保护)
                                                                                       │
[G1 底层 rt/lowstate] ──(KeepLast(1) 50Hz 无回调 .take())──► 50Hz OnnxTracker (CPU单线程零自旋 ~1.5-3ms)
                                                                       ▲               │
                                         单线程互斥异步 ◄──────────────┘               ▼
                                      OnnxGenerator (DDIM-4, ~18-25ms)       SafetyGuard 硬安全滤网 (INV-05)
                                                                                       │
                                                                    100Hz TX 线程 + _tx_wake_evt 即时唤醒 + 120ms 看门狗
                                                                                       │
                                                                                       ▼
                                                                             [G1 底层 rt/lowcmd (CRC32)]
```

> **关于 ONNX Runtime 与 TensorRT 说明**：`deploy_g1_onboard.py` 默认使用 `ONNX Runtime CPUExecutionProvider`（单线程 `intra_threads=1` + 关闭自旋 `allow_spinning=0`），且 **`--camera_source shm` 与 `--camera_source orbbec` 均已隔离到独立 `multiprocessing` 子进程**（彻底消除主控 50 Hz 回路 GIL 争用）。在 Orin NX（开启 `jetson_clocks`）实测 CPU ORT 已做到 `FSM Compute p99 = 6.65 ms`、`Loop p99 = 11.11 ms`（0 步 ≥ 20 ms），`Generator DDIM-4 = 42.6 ms < 120 ms`；因此当前保持零 CUDA Context 风险的 CPU ORT 为默认，3 个 `trtexec --fp16` 引擎（`0.60 / 0.30 / 3.37 ms`）保留作后续 Stage B 性能余量备选。

---

## 3. 阶段 0：代码同步、打包分发与 PC2 离线自检（不上电）

### 3.1 方式 A（推荐）：构建自校验独立部署包并分发到 PC2

在开发机 / 部署测试机上执行：
```bash
git fetch origin && git checkout v2-speed-opt && git pull --ff-only origin v2-speed-opt
python -u scripts/sim2real/build_g1_runner_bundle.py
# 生成 sim2real/dist/fusion-g1-runner-v35b.tar.gz（含 23 个文件 + Py3.8 AST 校验 + REVISION.txt + SHA256SUMS）
scp sim2real/dist/fusion-g1-runner-v35b.tar.gz unitree@<PC2_IP>:~/
```

登录 PC2（Jetson Orin NX）解压并验签：
```bash
ssh unitree@<PC2_IP>
rm -rf ~/fusion-g1-runner
tar -xzf ~/fusion-g1-runner-v35b.tar.gz -C ~
cd ~/fusion-g1-runner
cat REVISION.txt
sha256sum -c SHA256SUMS
```

### 3.2 方式 B：直接在 PC2 拉取完整仓库
```bash
git clone -b v2-speed-opt https://github.com/yzm671/sugar-fusion.git ~/sugar-fusion
cd ~/sugar-fusion && git pull --ff-only origin v2-speed-opt
```

### 3.3 核对 PC2 Python 环境与零 PyTorch 依赖

以实际环境路径为准（若使用 `~/fusion-venv` 则默认即可；若使用 Conda `g1-sdk311`，执行前 `export FUSION_PY=$(which python)`）：
```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export FUSION_PY="${FUSION_PY:-$HOME/fusion-venv/bin/python}"

"$FUSION_PY" -c "import sys, importlib.util as u; print('Py:', sys.version); print({m: u.find_spec(m) is not None for m in ['numpy','scipy','yaml','onnxruntime','unitree_sdk2py','cyclonedds','pyorbbecsdk','torch']})"
```
预期：`numpy / scipy / yaml / onnxruntime / unitree_sdk2py / cyclonedds` 均为 `True`（直连相机时 `pyorbbecsdk` 亦为 `True`）；`torch` 可为 `False`。

### 3.4 PC2 离线门禁与 `trtexec` FP16 实测（必过）

```bash
# 1. 静态 AST + SHA256 + 配置自检
bash run_real.sh preflight

# 2. 算子审计 + 机载延迟基准（硬预算：tracker_p99 < 6 ms, generator_max < 120 ms, loop_compute_p99 < 14 ms）
bash run_real.sh check --ddim_steps 4

# 3. 完整 9/9 离线部署回归测试（如在完整仓库目录可额外验证 TC-08/TC-11，独立包自动跑纯离线用例）
"$FUSION_PY" -u tests/test_sim2real_deployment.py

# 4. Jetson Orin NX TensorRT 8.5.2 FP16 引擎编译与实测记录
mkdir -p sim2real/models/v35b_trt_fp16
for pair in \
  "tracker.onnx:tracker_fp16.engine" \
  "generator_obs_encoder.onnx:obs_encoder_fp16.engine" \
  "generator_denoiser.onnx:denoiser_fp16.engine"; do
  onnx="${pair%%:*}"; eng="${pair##*:}"
  trtexec --onnx="sim2real/models/v35b_onnx/${onnx}" \
          --saveEngine="sim2real/models/v35b_trt_fp16/${eng}" --fp16
done
```
> **记录要求**：把 `orin_check.py` 指标与 3 个 `trtexec` 的 GPU Compute `median / p99` 耗时记录到 `docs/TEST_RESULTS_REPORT.md` Section 20。

### 3.5 上实机前 Sim2Sim 完整人工手动启停流程演练（Round 10 必测）

在上真机前，先在部署测试机（Ubuntu WSL2 原生 CycloneDDS 双进程 Sim2Sim）上用完全一致的**手动键盘流程**跑通一遍无障碍搬箱，验证「提前按 Enter 拦截 → 满 2.5 s 按 Enter 站立锁定 → `[ARMED]` 持续锁站不偷跑 → 按 `g` 搬箱 → 放箱自动 `SAFE_STAND` 锁站 → 按 `o` 阻尼保护」：

```bash
# 终端 1：启动虚拟真机 MuJoCo + 原生 CycloneDDS 桥（无障碍直行场景）
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
python -u scripts/sim2real/virtual_g1_sim_bridge.py \
  --preset straight --seed 42 --transport dds --dds_domain_id 1 --dds_interface lo \
  --shm_path /dev/shm/fusion-gemini335-manual.v1 --no_stl --noise_scale 1.0 --action_delay_ms 12.0 \
  --max_sec 65 --summary_json /tmp/r10_manual_truth.json

# 终端 2：启动实机同款 --manual_start 主控（交互式操作，勿传 --auto_enter_after_sec）
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u scripts/sim2real/deploy_g1_onboard.py \
  --lowlevel_transport dds --dds_domain_id 1 --dds_interface lo \
  --camera_source shm --shm_path /dev/shm/fusion-gemini335-manual.v1 \
  --move_xy 0.90 0.0 --manual_start --ddim_steps 4 --max_sim_sec 60
```

**交互核对清单**：
1. 在 `PRE_HANGING` 启动 `1 s` 时故意按 `Enter` → 终端必须打印 `[BLOCKED] PRE_HANGING ramp incomplete ...` 且不跳态；
2. 等 `2.5 s` 看到 `[READY] PRE_HANGING 2.5s ramp complete!` 后按 `Enter` → 切入 `GROUND_VERIFY -> SEARCH_AND_STAND` 闭环站立锁定；
3. 约 `1.5 s` 后看到 `[ARMED] Stand-locked & box ready ... Press 'g' to start CARRY_ACTIVE` → **故意等待 3~5 秒不按 `g`**，确认机器人原地平稳站立锁定、绝不擅自迈步；
4. 按 **`g`** 键 → 立即进入 `CARRY_ACTIVE`，自主走近、抱箱、搬运 `+0.90 m`、放下并**自动锁定在 `SAFE_STAND`**（可选在持箱中按 `p` 暂停 2 s 再按 `p` 恢复）；
5. 在 `SAFE_STAND` 稳站 `3 s` 后按 **`o`** 键 → 1 帧进入 `DAMPING_HOLD`（100 Hz `kp=0, kd=8.0`），确认终端提示挂稳吊绳后再按 **`Enter`** 保存 `run.npz` 并退出；
6. 跑 `analyze_run_npz.py` 核对完整状态序列 `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND -> DAMPING_HOLD`。

---

## 4. 阶段 1（`R1`）：三大传感器与总线只读空测（电机不上力）

**目标**：在不发送任何 `kp > 0` 指令的前提下，分别验证 `rt/lowstate`、`FAST-LIO2 UDP 28510`、Orbbec Gemini 335 三路输入全部畅通、坐标系符号 100% 正确。

### 4.1 核对 G1 底层 `rt/lowstate`（`domain=0, eth0`）
确保 G1 已处于底层调试模式（关闭运控 `ai` 模式），运行 3 秒只读探针：
```bash
"$FUSION_PY" - <<'EOF'
import time
from scripts.sim2real.deploy_g1_onboard import UnitreeG1LowLevelBridge
br = UnitreeG1LowLevelBridge(transport="dds", dds_domain_id=0, dds_interface="eth0")
br.connect_lowstate()
t0 = time.monotonic()
n = 0
while time.monotonic() - t0 < 3.0:
    ls = br.read_lowstate()
    if ls.valid:
        n += 1
        if n in (1, 50, 100):
            print(f"n={n} age={ls.age_ms:.1f}ms q0..3={ls.q_sdk[:4].round(3)} imu_q={ls.imu_quat_wxyz.round(3)} mode_m={ls.mode_machine} temp_max={ls.motor_temp_max_c:.1f}C")
    time.sleep(0.02)
print("Total valid reads in 3s:", n)
EOF
```
**通过标准**：3 秒内读到 `~140~150` 帧，`age_ms < 20 ms`，`mode_machine == 5`，`temp_max < 65°C`，静态站立时 `imu_quat_wxyz` 接近 `[1, 0, 0, 0]`（滚转/俯仰 `< 5°`）。

### 4.2 核对 Mid-360S + `FAST-LIO2` UDP `28510`
确保 `FAST-LIO2` 里程计节点已启动并向 `127.0.0.1:28510` 推流，运行 5 秒只读探针（期间缓慢将机器人/支架向前推约 `0.3 m`、向左移约 `0.2 m`）：
```bash
"$FUSION_PY" - <<'EOF'
import time
from scripts.sim2real.deploy_g1_onboard import FastLioUdpReceiver
rx = FastLioUdpReceiver(host="127.0.0.1", port=28510, inverted_roll_pi=True)
rx.bind()
t0 = time.monotonic()
while time.monotonic() - t0 < 5.0:
    T, age = rx.drain()
    print(f"rx={rx.rx_count:3d} age={age:5.1f}ms pos_w={T[:3,3].round(3)} R00..10={T[:2,0].round(2)}")
    time.sleep(0.2)
rx.close()
EOF
```
**通过标准**：
- 5 秒内 `rx_count ≈ 45~55`（约 10 Hz），`age < 150 ms`；
- 机器人朝正前方推 `0.3 m` 时 `pos_w[0]` 增加约 `+0.30 m`，朝左侧移 `0.2 m` 时 `pos_w[1]` 增加约 `+0.20 m`；
- **如果左右/上下符号反了**：检查 `FAST-LIO2` 输出是否已经补偿了 Mid-360S 倒装——若已补偿，将 `g1edu_u2_v6_v35b.yaml` 中的 `sensors.mid360s.inverted_roll_pi` 改为 `false` 再复测！

### 4.3 核对 Orbbec Gemini 335 3D 纸箱感知（实机光照检查）
先确认 USB 3.2 6 号口枚举正常（VID:PID `2bc5:0800`）并查出序列号：
```bash
lsusb | grep -i 2bc5
```
将标准纸箱摆在机器人正前方约 `0.90 m` 地面处（`0°` 与 `90°` 各测一次），运行只读检测探针（SHM 模式或直连 `orbbec` 模式二选一）：
```bash
# 直连相机示例（若使用外部 SHM 守护进程，把 OrbbecGemini335D2CReader 改为 ShmGemini335Reader("/dev/shm/fusion-gemini335-1000.v1")）
"$FUSION_PY" - <<'EOF'
import time, numpy as np
from scripts.sim2real.gemini335_camera import OrbbecGemini335D2CReader
from scripts.sim2real.kinematics_np import G1NumpyKinematics
from scripts.sim2real.deploy_g1_onboard import GeminiLiveVisionAdapter
reader = OrbbecGemini335D2CReader(width=848, height=480, fps=30, decode_color_bgr=True)
reader.start()
kin = G1NumpyKinematics().compute_state(np.zeros(29))
vis = GeminiLiveVisionAdapter(reader=reader, use_rgb_prior=True)
try:
    time.sleep(0.5)
    g = vis.check_ground(kin)
    print("Ground check (valid, tilt_deg, h_err_m):", g)
    for k in range(10):
        det, is_new = vis.poll_detection(kin)
        if det is not None:
            print(f"[{k}] valid={det.valid} mode={det.mode} conf={det.confidence:.2f} pts={det.num_cluster_points} pos_b={det.obj_pos_b.round(3)} col_ratio={det.color_inlier_ratio:.2f}")
        time.sleep(0.15)
finally:
    reader.stop()
EOF
```
**通过标准**：
- `det.valid == True`、`mode == "top_rect"`、`conf >= 0.65`、`pos_b[0]` 与卷尺实测躯干到箱心距离偏差 `< 3 cm`；
- **若 `col_ratio` 过低导致检不出纸箱**（实际灯光偏暖/偏冷/纸箱非标准牛皮色）：临时把 `g1edu_u2_v6_v35b.yaml` 中 `sensors.gemini335.use_rgb_prior` 设为 `false`（纯几何深度在空场 `R1~R6` 同样精准，仅杂物避障 `B1~B3` 需针对实验室纸箱色温更新 `CARDBOARD_COLOR_PRIOR`）。

---

## 5. 阶段 2（`R2`）：龙门架悬空上电与急停验证

**机械准备**：机器人悬吊在龙门架上，双脚离地 `3~5 cm`，周围 2 m 内清场，操作员左手握 Unitree 遥控器（手指就位 `L2+B`），右手就位 PC2 终端键盘 **`o`**。

启动 Stage A 空场主控（按实际相机来源二选一）：
```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# 方式 1：使用外部 SHM 相机服务
bash run_real.sh session --camera_source shm --shm_path /dev/shm/fusion-gemini335-1000.v1 --move_xy 0.90 0.0
# 方式 2：主控直连 Orbbec Gemini 335（填入实际序列号）
# bash run_real.sh session --camera_source orbbec --camera_serial <YOUR_SN> --move_xy 0.90 0.0
```

**操作与验收**：
1. 观察终端打印 `LowState synced! In PRE_HANGING (2.5s ramp)`；
2. 观察 29 个关节在 2.5 s 内平滑收拢到默认站立构型，**无抽搐、无异响、无超限报错**；
3. **测试急停 1**：在悬空状态按终端 **`o`** → 立即打印 `[DAMPING_HOLD] Reason=operator_o_key`，用手轻推肢体确认处于柔和阻尼态（`kp=0, kd=8.0`），确认吊稳后按 **`Enter`** 退出保存 `run.npz`；
4. **测试急停 2**：重新启动进 `PRE_HANGING`，改按遥控器 **`L2 + B`** → 确认同样 1 帧进入 `DAMPING_HOLD`（`Reason=remote_L2_B_estop`）并按 `Enter` 保存退出；
5. 运行诊断核对：`"$FUSION_PY" -u scripts/sim2real/analyze_run_npz.py logs/sim2real/session_<时间戳>/run.npz`，确认 `TX Watchdog Trips == 0`、`Write Fails == 0`、`LowState Age == 0`。

---

## 6. 阶段 3（`R3`）：双脚落地站立、`c` 键在线标定与实机延迟体检（最关键闸门！）

**机械准备**：在 `PRE_HANGING` 2.5 s 柔顺插值完成后，缓慢下放龙门架让双脚完全平踩地面、机身自然直立（吊绳微松 `3~5 cm` 仍随时可拉住），**暂不放纸箱**。

**操作与验收**：
1. 按 **`Enter`** 进入 `GROUND_VERIFY`（50 Hz 闭环站立）；
2. **在线地面标定**：若终端提示地面倾角/高度超限停留在 `GROUND_VERIFY`（常见于支架存在 1°~6° 装配误差），保持机器人安静站立并按一次 **`c`** 键：
   - 等待 ~200 ms，确认打印：
     `Calibrated gemini335_calib.yaml (rpy=(...,...,0.00)deg, tilt=...deg, h=...mm, inliers=..., frames=3, fallback=False). [READY] Entered SEARCH_AND_STAND.`
   - 核对残差 `tilt < 1.0°` 且 `|h| < 15 mm`，且 `sim2real/configs/gemini335_calib.yaml` 已自动落盘；
3. **原地站立 10~15 秒观察与黑匣子延迟体检**：
   - 进入 `SEARCH_AND_STAND` 后原地站立 `10~15 s`，肉眼观察双腿、腰部与脚踝是否平稳；
   - 按 **`o`** 切阻尼，拉紧吊绳后按 **`Enter`** 保存 `run.npz`，立即跑 `analyze_run_npz.py`！
4. **R3 决策闸门（必检）**：
   - ✅ **放行条件**：`FSM Compute p99 < 14.0 ms`、`Full 50Hz Loop p99 < 20.0 ms`、`LowState Age p99 == 0.00 ms`、`TX WD == 0/0`、站立平稳（`Ankle High-Freq Jitter < 0.25°`，无 1 Hz 前后俯仰自激晃动） → **直接进入阶段 4（`R4` 搬箱）**！
   - ⚠️ **暂缓条件**：若真机站立肉眼明显发晃、脚踝高频异响或出现前后自激俯仰（说明真机 `PC2 ↔ G1` 实际闭环延迟已超过当前零延迟训练 Tracker 的 `~24~30 ms` 稳定窗） → **暂停进入搬箱，先执行第 9 节换装服务端 `v3.5c` 延迟 DR 微调版 `tracker.onnx` 再重测 `R3`**！

---

## 7. 阶段 4（`R4 ~ R6`）：Stage A 无障碍实机搬箱（渐进加压）

> **每次搬箱前必做动作**：当终端打印 `[ARMED] Stand-locked & box ready (gdist=0.90m). Press 'g' to start CARRY_ACTIVE (or 'o' to damp).` 时，**机器人会保持原地闭环站立锁定**；确认龙门架护绳已预松 `40~45 cm`、纸箱位置正常且周围清空后，再按 **`g`** 键正式启动搬箱。

### 7.1 `R4` — 空场直行搬运（`0.90 m`）
- **启动**：`bash run_real.sh session --camera_source <shm|orbbec> --move_xy 0.90 0.0`（已内置 `--manual_start`）；
- **摆箱与手动发令**：在 `SEARCH_AND_STAND` 下将纸箱正对机器人（`0°`），距躯干 `0.85~0.95 m`，松手静置 `1.5 s` → 观察终端打印 **`[ARMED]`**（机器人继续稳稳原地站立锁定不迈步） → 确认护绳已预松后按 **`g`** 启动 `CARRY_ACTIVE`；
- **验收**：
  - 走近停步时**不踢飞箱子**（实测蹲前位移 `≤ 4 cm`）；
  - 双掌稳健夹持起箱（黑匣子高位 `palm_span_m ≈ 0.30 m`）、行进无剧烈摇摆、送到目标 `+0.90 m` 处平稳放下；
  - 放箱后**自动切入 `SAFE_STAND` 闭环站立锁定**（不自动瘫软，也不会擅自再次搬箱）；
  - 站稳 `3 s` 后按 **`o`** 切阻尼保护 → 拉稳吊绳按 **`Enter`** 保存 `run.npz`。

### 7.2 `R5` — 90° 横向箱与斜向目标
- 将纸箱旋转 **`90°`** 摆放（测试 C2 对称识别 + 转向绕抱 + 放箱朝向进近跑道），先测 `--move_xy 0.90 0.0`，通过后再测斜向目标 `--move_xy 1.00 -0.40`；
- 核对放箱位置误差 `< 15 cm`、C2 朝向误差 `< 15°`。

### 7.3 `R6` — 持箱锁臂暂停（`p` 键）与换位重捕
- **持箱暂停**：在 `CARRY_ACTIVE` 抱起箱子行进途中按终端 **`p`**（或空格）→ 确认腿腰平稳回站姿、**双臂锁死持箱不掉**；保持 3 秒后再按 **`p`** → 恢复继续搬运至 `SAFE_STAND`；
- **空手中途移箱重捕**：放箱进入 `SAFE_STAND` 后按 `p` 返回 `SEARCH_AND_STAND`，或空手刚起步时人工将纸箱横向移动 `> 20 cm` 放稳，确认主控重锚目标并完成新一轮搬运。

---

## 8. 阶段 5（`B1 ~ B3`）：Stage B 软障碍世界系避障（仅当 Stage A 全通后）

**安全约束**：
- 全部障碍物**严禁使用硬桌腿/铁柱**，必须使用**空纸箱或泡沫软柱**；
- 目标落点距最近障碍物边缘保留 **`≥ 0.25 m`** 净空；
- 全程保持 `40~45 cm` 预松龙门架保护绳与双人护机（一人盯急停、一人控护绳）。

**启动命令**：
```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash run_real.sh session-clutter --camera_source <shm|orbbec> --move_xy 1.00 -0.60
```

**渐进场景**：
- **`B1`**：搬运侧前方仅放 1 个软障碍柱，验证 `known_obstacles >= 1`、空手绕障不碰柱；
- **`B2`**：目标箱旁放 1 个非牛皮色（如蓝色/白色）杂物箱（距目标箱 `≥ 0.25 m`），验证 RGB+D 颜色先验不误抓杂物箱；
- **`B3`**：组合 2~4 个软障碍物模拟 `rot90_clutter`，核对黑匣子 `lift_stand_complete` 仅在 `pelvis_z_m >= 0.68 m` 且 `est_obj_z_m >= 0.56 m` 站直后才开始携箱绕障（`nav_detouring` 等待期为 `0`），零碰撞进入 `SAFE_STAND`。

---

## 9. 黑匣子审计、排障速查与 `v3.5c` 延迟 DR 权重热替换 SOP

### 9.1 每局必跑黑匣子分析命令
```bash
"$FUSION_PY" -u scripts/sim2real/analyze_run_npz.py logs/sim2real/session_<时间戳>/run.npz
```
额外核对 Round 8/9 新增的 8 个实机审计数组（`read_ms / kin_vis_ms / lift_stand_complete / lift_rise_steps / pelvis_z_m / est_obj_z_m / nav_detouring / fusion_state / palm_span_m`）：
```bash
"$FUSION_PY" - logs/sim2real/session_<时间戳>/run.npz <<'EOF'
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
ca = (d["fsm_state"] == "CARRY_ACTIVE")
fk = (d["fusion_state"] == "BLIND_FK_LOCK")
lsc = np.where(d["lift_stand_complete"] > 0)[0]
print("steps=", len(d["t_s"]), "carry_steps=", int(np.sum(ca)), "fault=", str(d["fault_reason"]))
if np.any(ca):
    print("carry loop p50/p99/max (ms):", np.percentile(d["loop_total_ms"][ca], [50, 99, 100]).round(2))
    print("carry read/kin/fsm p99 (ms):", [round(float(np.percentile(d[k][ca], 99)), 2) for k in ("read_ms", "kin_vis_ms", "compute_ms")])
if len(lsc):
    i = int(lsc[0])
    print(f"first lift_stand_complete idx={i} rise_steps={int(d['lift_rise_steps'][i])} pz={d['pelvis_z_m'][i]:.3f}m est_oz={d['est_obj_z_m'][i]:.3f}m")
if np.any(fk):
    sp = d["palm_span_m"][fk]
    print(f"BLIND_FK_LOCK steps={int(np.sum(fk))} palm_span min/p50/max={sp.min():.4f}/{np.median(sp):.4f}/{sp.max():.4f}m")
EOF
```

### 9.2 实机常见异常速查表

| 现象 / 报错 | 常见根因 | 立即处置办法 |
| :--- | :--- | :--- |
| `Waiting for first valid LowState frame...` 卡住 | 网卡名不是 `eth0`、DDS domain 不是 `0` 或未退出运控 `ai` 模式 | 核对 `ip a` 网卡名，传 `--dds_interface <NIC> --dds_domain_id 0`；确认 G1 处于 Debug 底层模式 |
| `Soft fault: LIO timeout` | `FAST-LIO2` 未启动、端口不是 `28510` 或丢包 `> 500 ms` | 用第 4.2 节探针核对 `UDP 28510` 是否有 10 Hz 包；检查 Mid-360S 网口 `192.168.123.120` |
| `GROUND_VERIFY` 反复不通过 | 35° 支架存在 1°~6° 装配倾角，或地面有反光/遮挡 | 保持双脚踩平、前方地面无杂物，按 **`c`** 键做 3 帧中值标定；若仍失败，检查 `check_ground` 内点数与残差 |
| 站立时脚踝高频抖动或 1 Hz 前后晃 | 真机闭环总延迟逼近/超过 `25~30 ms`（当前权重为零延迟训练） | 立即按 `o` 结束，保存 `run.npz` 并按第 9.3 节换装服务端 **`v3.5c` 延迟 DR 微调版 `tracker.onnx`** |
| 室内灯光下检不出纸箱或置信度 `< 0.4` | 实际纸箱表面色温/反光偏离 `CARDBOARD_COLOR_PRIOR` | 空场测试可先将 `use_rgb_prior: false` 验证纯几何检测；避障前采集实景 RGB 校准颜色阈值 |
| `Loop p99 > 20 ms` | CPU 被后台服务抢占或未设置单线程环境变量 | 强制 `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`，关闭无关可视化/录屏进程，切 Orin NX `nvpmodel -m 0` + `jetson_clocks` |

### 9.3 服务端 `v3.5c` 延迟 DR 微调权重说明与后续热替换流程（零代码改动）

当前仓库 `sim2real/models/v35b_onnx/tracker.onnx`（SHA256 前缀 `9683697b`）**已内置 `v3.5c` 延迟 DR 微调权重**（`TRK_ENVS=2048` 601 iters，动作延迟 `0/20/40 ms` + 相机延迟 `40/60 ms` @ 25 Hz ZOH，实景 `30 ms` 高延迟下由 `v3.5b` 侧翻提升为 `8.4 cm / 0.3°` 稳过 `SAFE_STAND`）。后续如需继续热替换新版 Tracker，仅需 **3 步**（无需修改任何部署代码、也无需重训 Generator）：
1. 备份旧权重并将新版 `tracker.onnx` 与 `tracker_meta.json` 覆盖到 `sim2real/models/v35b_onnx/`；
2. 重新执行 `bash run_real.sh preflight && bash run_real.sh check --ddim_steps 4`（及重新 `build_g1_runner_bundle.py` 更新 `SHA256SUMS` 并用 `trtexec` 复编 `tracker_fp16.engine`）；
3. 直接从阶段 3（`R3` 落地站立）开始复测，对比换权重前后的 `Ankle High-Freq Jitter` 与 `SAFE_STAND` 腿/腰/臂 `d2` 抖动指标。

---

## 10. 实机测试结果回传规范

请将实机测试结果**追加**到 [docs/TEST_RESULTS_REPORT.md](./TEST_RESULTS_REPORT.md) 的 **Section 21**（勿改动 Section 1~20），包含：
1. PC2 实际环境（JetPack / Python / `onnxruntime` / `unitree_sdk2py` / `cyclonedds` / `TensorRT` / `pyorbbecsdk2` 版本与相机取流方式 `shm` 或 `orbbec`）；
2. `orin_check.py` 与 3 个 `trtexec --fp16` GPU 实测耗时；
3. `R1 ~ R6`（及可选 `B1 ~ B3`）每局的 `analyze_run_npz.py` 表格、新增 8 列审计摘要、实际卷尺落点误差，以及任何现场异常现象（如站立晃动频率、光照漏检、箱体打滑等）；
4. 提交并推送至 `origin/v2-speed-opt`，主开发机拉取后即可按实机黑匣子精准调优。
