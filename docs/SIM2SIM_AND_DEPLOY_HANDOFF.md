# SUGAR v3.5b Unitree G1 EDU — SDK 级 Sim2Sim 与实机部署交接指南

> **适用对象**：已配好 Ubuntu / Linux 环境（含 `unitree_sdk2py`、`cyclonedds`、`mujoco`、`onnxruntime`，及可选 Jetson Orin NX `TensorRT 8.5.2` / G1 实机）的远程测试主机或 AI 协作代理。
> **协作闭环**：拉取本仓库最新代码 → 按本文档依次执行 **离线体检 → 双进程 SDK/DDS Sim2Sim →（如有实机）PC2 渐进验证** → 将实测数据与异常现象填入 [TEST_RESULTS_REPORT.md](./TEST_RESULTS_REPORT.md) 并 `git push` 回仓库，主开发机将拉取该报告并针对性调优。

---

## 0. 仓库拉取与环境核对

```bash
# 首次拉取（如已克隆则直接 git fetch && git checkout && git pull）
git clone -b v2-speed-opt https://github.com/yzm671/sugar-fusion.git
cd sugar-fusion
git pull origin v2-speed-opt
```

> **重要说明（Round 2 / Round 3 更新）**：
> - 本仓库已直接附带 **3 个 Jetson TensorRT 8.5.2 安全 Opset-16 ONNX 模型**（位于 `sim2real/models/v35b_onnx/`，总计 ~57.5 MB）及 **默认箱体资产**（`sim2real/assets/CarryBoxUnified/box_spec.json`，`0.34×0.30×0.28 m, 0.75 kg`），**从干净仓库克隆即可零 PyTorch、零手动生成资产直接跑通全套 9/9 离线测试 (`TC-01~TC-12`)、ONNX 机载推理与双进程 SDK/DDS Sim2Sim**（Round 3 起 [scene_builder.py](../scripts/sim2sim/scene_builder.py) 与 [virtual_g1_sim_bridge.py](../scripts/sim2real/virtual_g1_sim_bridge.py) 亦已切换到纯 NumPy 运动学 [kinematics_np.py](../scripts/sim2real/kinematics_np.py)，完全不依赖 `torch` 或 `sugar_rl`）。
> - `scripts/sim2real/` 已与 `scripts/sim2sim/`、`torch`、`mujoco` 彻底解耦（独立 `scripts/sim2real/obstacle_planner.py` + `scripts/sim2sim/__init__.py` 按需懒加载），独立部署包 `fusion-g1-runner-v35b.tar.gz` 解压到源树外即可零 PyTorch 直接运行。
> - 若测试机已有 G1 STL 网格文件（`descriptions/robots/g1/...`），放到仓库根目录 `descriptions/` 下会自动加载精细 STL；若没有，[scene_builder.py](../scripts/sim2sim/scene_builder.py) 会自动退化为精确 CAD 惯量 + 与实机 STL 内表面对齐的 6 mm 柔顺橡胶手几何体，不影响动力学验证。

激活你的目标 Python 环境（PC2 上为 Python `3.8.10` 的 `~/fusion-venv`，开发机可为 Python `3.8 ~ 3.11`），先检查依赖：

```bash
python -c "import importlib.util as u; print({m: u.find_spec(m) is not None for m in ['numpy','scipy','yaml','mujoco','onnxruntime','unitree_sdk2py','cyclonedds']})"
```

---

## 阶段 1：零电机离线自检与 TensorRT 8.5.2 FP16 编译（必做）

### 1.1 跑通 12 项离线部署与安全不变量测试 (`TC-01 ~ TC-12`)

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u tests/test_sim2real_deployment.py
```

验收点：
- `TC-01`：全部 `scripts/sim2real/*.py` 与测试脚本通过 **Python 3.8.10 AST** 语法门禁（`INV-01`）。
- `TC-02 ~ TC-07`：硬故障毫秒滤网、统一 `kd=8.0` 阻尼、`>= 0.55 m` 搬距门禁、持箱锁臂暂停（`SDK 15..28` + `contact=1.0`）、单线程互斥 `AsyncPlanner`、`L2+B` 1 帧阻尼、`run.npz` 落盘。
- `TC-08`：零 PyTorch ONNX 500 Hz MuJoCo 闭环完整抱起—搬运—放箱（参考基线：落点误差 `5.7 cm`）。
- `TC-09`：算力门槛 + 构建 `fusion-g1-runner-v35b.tar.gz` + **源树外独立解压 + 空 `PYTHONPATH` + 屏蔽 `torch/mujoco/sugar_rl` 子进程实测 `orin_check.py --mode preflight` 与 `deploy_g1_onboard.py --help`**。
- `TC-10`：Gemini 335 SHM 二进制读写 + `(+1.30°, +5.52°)` 支架倾角在线地面标定恢复（残差 `< 0.01°`）。
- `TC-11`：真实双进程（`virtual_g1_sim_bridge.py` ↔ `deploy_g1_onboard.py`）跨进程 UDP + LIO + SHM 端到端闭环（强制断言 `tx_watchdog_trips == 0`、`lowstate_age_max < 80 ms`、`min_pelvis_z_active > 0.38 m`）。
- `TC-12`：Round 1 / Round 2 远程问题回归门禁（`unitree_sdk2py 1.0.1` `_Channel__reader._Reader__reader` 非阻塞 `.take()` 且严禁调用 `Channel.Read(0)`、回环 `lo` 单播 XML、全零 `rot6d` NaN 保护、放箱后禁重锚、`gemini335_calib.yaml` 同步/异步标定真实 `num_inliers` 与双提示保留、卡顿/看门狗后永久锁存阻尼防恢复漏出 `kp>0`）。

### 1.2 运行机载算力与 ONNX 算子体检 (`orin_check.py`)

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u scripts/sim2real/orin_check.py --mode all --ddim_steps 4
```

**硬预算门槛（`INV-11`）**：
- 所有 3 个 ONNX：`opset <= 16`、`trt85_safe=True`、`forbidden=[]`（零 `LayerNormalization` / `ScaledDotProductAttention` / `IsNaN`）。
- `tracker_p99_ms < 6.0 ms`、`generator_max_ms < 120.0 ms`、`loop_compute_p99_ms < 14.0 ms`。

### 1.3 （仅 Jetson Orin NX / 装有 TensorRT 的机器）验证 TensorRT 8.5.2 FP16 编译与精度

```bash
mkdir -p sim2real/models/v35b_trt_fp16
trtexec --onnx=sim2real/models/v35b_onnx/tracker.onnx \
        --saveEngine=sim2real/models/v35b_trt_fp16/tracker_fp16.engine --fp16
trtexec --onnx=sim2real/models/v35b_onnx/generator_obs_encoder.onnx \
        --saveEngine=sim2real/models/v35b_trt_fp16/obs_encoder_fp16.engine --fp16
trtexec --onnx=sim2real/models/v35b_onnx/generator_denoiser.onnx \
        --saveEngine=sim2real/models/v35b_trt_fp16/denoiser_fp16.engine --fp16
```

请把 `trtexec` 输出的 GPU Compute `median / p99` 耗时记录到 [TEST_RESULTS_REPORT.md](./TEST_RESULTS_REPORT.md)。

---

## 阶段 2：双进程 SDK2 CycloneDDS 虚拟真机 Sim2Sim（最贴近实物链路）

此阶段把 **MuJoCo 虚拟 G1 机器人** 与 **一字不改的真机主控 `deploy_g1_onboard.py`** 彻底拆成两个独立进程，通过真实的 **Unitree SDK2 CycloneDDS（`rt/lowstate` 500 Hz / `rt/lowcmd` 100 Hz CRC32）+ Mid-360S UDP `28510` + Gemini 335 30 Hz SHM** 联调：

```text
[终端 1: virtual_g1_sim_bridge.py]              [终端 2: deploy_g1_onboard.py]
  500Hz MuJoCo 虚拟 G1 + 橡胶手 + 纸箱           生产级 5_session 单进程主控 (零 PyTorch)
    ├── CycloneDDS rt/lowstate (500Hz) ────────► KeepLast(1) 50Hz 无回调 Read()
    ├── UDP 127.0.0.1:28510    (10Hz)  ────────► FastLioUdpReceiver (T_W_torso)
    ├── SHM /tmp/fusion-gemini335-1000.v1 ─────► ShmGemini335Reader -> DepthBoxEstimator
    └── CycloneDDS rt/lowcmd   (100Hz) ◄──────── SafetyGuard -> 100Hz TX + 120ms 看门狗
```

> **提示（Round 2 ~ Round 5 原生修复）**：
> - 若主机装有 `unitree_sdk2py` + `cyclonedds`（推荐）：两侧直接使用 **`--transport dds` / `--lowlevel_transport dds` + `--dds_domain_id 1 --dds_interface lo`**。代码已内置解析 **`unitree_sdk2py 1.0.1` `channel._Channel__reader._Reader__reader`**（并附公有 `cyclonedds.sub.DataReader` 兜底，彻底移除在 `cyclonedds 0.10.2` 会无限阻塞的 `Channel.Read(0)`）、虚拟桥先发 `LowState` 再轮询 `LowCmd`，以及 **`lo` 网卡自动注入 CycloneDDS 单播 XML**（`<AllowMulticast>false</AllowMulticast>` + `Peer 127.0.0.1`），**无需任何外部测试适配脚本**！
> - 仿真侧相机渲染与主控侧 SHM 视觉检测均已隔离为独立 **`multiprocessing` 子进程**（单线程 `llvmpipe`/`OMP=1`，零 Python GIL 抢占；`GROUND_VERIFY` 5 Hz、`BLIND_FK_LOCK` 自动休眠释放核心，主控 ONNX Runtime 默认 `intra_threads=1` + 关闭 `allow_spinning` 彻底消除 4 核 CPU 自旋抢核，A* 路径规划带硬墙钟时间上限）；10 Hz LIO 与 **50 Hz 骨盆 IMU + 腰部 3-DoF FK (`R_pel @ R_pelvis_torso`)** 精确合成躯干 `T_W_torso`，内置大倾角宽带首按 `c` 标定、`rot90` 放箱前朝向进近跑道引导与 50 Hz 空手避障实时刷新。
> - 主控 120 ms 看门狗与主循环 `>120 ms` 进程卡顿（`SIGSTOP/SIGCONT`）均会永久锁存 `kp=0, kd=8.0` 软阻尼；`UnitreeG1LowLevelBridge` 在 `Write(cmd)` 外预序列化并在 `cmd.serialize()` 内紧邻 C 层 `ddspy_write` 执行二次新鲜度复检，虚拟仿真桥同步排空全部样本并逐 500 Hz 物理步记录 `rx_post_latch_applied_nonzero_kp_steps` 与 `rx_watchdog_latch_sim_t`。
> - 若未装 CycloneDDS 仅想测跨进程链路：把 `dds` 替换为 `udp` 即可。

### 2.1 用例 S1 — 空场直行搬运（Stage A 基线，`straight`）

**终端 1（启动虚拟 G1 机器人）**：
```bash
python -u scripts/sim2real/virtual_g1_sim_bridge.py \
    --transport dds --dds_domain_id 1 --dds_interface lo \
    --preset straight --noise_scale 1.0 --action_delay_ms 12.0 \
    --shm_path /tmp/fusion-gemini335-1000.v1 \
    --summary_json logs/sim2real/s1_straight_truth.json --viewer
```

**终端 2（启动生产主控程序）**：
```bash
python -u scripts/sim2real/deploy_g1_onboard.py \
    --lowlevel_transport dds --dds_domain_id 1 --dds_interface lo \
    --camera_source shm --shm_path /tmp/fusion-gemini335-1000.v1 \
    --move_xy 0.90 0.0
```

**操作流程**（和真机操作 100% 一致）：
1. 终端 2 打印 `LowState synced! In PRE_HANGING (2.5s ramp)` → 等待 2.5 秒后按 **`Enter`**；
2. 自动进入 `GROUND_VERIFY` → 地面校验通过后自动进入 `SEARCH_AND_STAND` → 静止 1.5 秒后自动进入 `CARRY_ACTIVE` 完成抱起、搬运 0.90 m、放下 → 自动进入 `SAFE_STAND` 闭环站立（**不自动瘫软**）；
3. 放箱完成后在终端 2 按 **`o`** 触发全 29 关节 `kd=8.0` 软阻尼 → 再按 **`Enter`** 退出保存 `run.npz`。

### 2.2 用例 S2 — 支架倾角注入 + 按 `c` 在线地面标定 + `90°` 旋转箱 (`rot90`)

验证真实 G1 头部支架存在 `(+1.30°, +5.52°)` 倾角误差时的在线标定与 90° 横向箱抱起：

**终端 1**：
```bash
python -u scripts/sim2real/virtual_g1_sim_bridge.py \
    --transport dds --dds_domain_id 1 --dds_interface lo \
    --preset rot90 --noise_scale 1.0 --calib_err_rpy_deg 1.30 5.52 0.0 \
    --shm_path /tmp/fusion-gemini335-1000.v1 \
    --summary_json logs/sim2real/s2_rot90_calib_truth.json --viewer
```

**终端 2**：同 S1 启动；按 `Enter` 进入 `GROUND_VERIFY` 后，因注入了 5.5° 倾角会停在 `GROUND_VERIFY` 安全站立，此时按 **`c`** 键触发在线地面标定，观察终端打印 `Calibrated gemini335_calib.yaml (..., inliers=...)` 及 `[READY] Entered SEARCH_AND_STAND`（配置验收门槛：`tilt < 1.0°` 且 `|height_err| < 15 mm`，含 `noise_scale=1.0` 时实测残差通常 `0.15°~0.25°`），自动完成 90° 箱搬运。

> **注意**：S2 结束后，请删除或重置 `sim2real/configs/gemini335_calib.yaml`（回到 `[0, 0, 0]`），再跑后续不注入倾角的用例！

### 2.3 用例 S3 — 持箱锁臂暂停（`p` 键）与续搬 + 轻箱 (`0.40 kg`)

在 S1 启动参数中加上 `--box_mass 0.40`；当机器人抱起箱子走在半路时：
1. 在终端 2 按 **`p`**（或空格）→ 观察机器人腿腰平滑回站姿、**双臂锁死在抓握位且不掉箱**；
2. 保持 3 秒后再次按 **`p`** → 观察机器人原地恢复 `CARRY_ACTIVE` 继续搬到终点放下。

### 2.4 用例 S4 — Stage B 实体杂物世界系 A* ESDF 避障 (`rot90 + --clutter`)

> **Round 2 场景净空修正**：`--preset rot90 --clutter` 会自动选用经碰撞净空校验的 `rot90_clutter` 几何（箱起点 `(1.30, 0.45, 0.14)`、目标 `(2.30, -0.15, 0.14)`，相对位移 `--move_xy 1.00 -0.60`，与蓝箱 `(1.88, 0.42)` 净距 `16 cm` 无冲突）。

**终端 1**：
```bash
python -u scripts/sim2real/virtual_g1_sim_bridge.py \
    --transport dds --dds_domain_id 1 --dds_interface lo \
    --preset rot90 --clutter --noise_scale 1.0 --action_delay_ms 12.0 \
    --shm_path /tmp/fusion-gemini335-1000.v1 \
    --summary_json logs/sim2real/s4_clutter_truth.json --viewer
```

**终端 2**（加上 `--move_xy 1.00 -0.60 --enable_avoidance`）：
```bash
python -u scripts/sim2real/deploy_g1_onboard.py \
    --lowlevel_transport dds --dds_domain_id 1 --dds_interface lo \
    --camera_source shm --shm_path /tmp/fusion-gemini335-1000.v1 \
    --move_xy 1.00 -0.60 --enable_avoidance
```

验收点：不误抓蓝色杂物箱、空手绕过桌腿立柱、抱箱后绕过障碍送达目标并自动进入 `SAFE_STAND`、`clutter_contact_substeps == 0`、`TX Watchdog Trips == 0`。

### 2.5 用例 S5 — 进程卡顿 / 看门狗 (`120 ms`) 与 `o` 键急停安全测试

在 S1 运行途中测试：
- 终端 2 按 `o`：确认 1 帧进入 `kp=0, kd=8.0` 软阻尼；
- 或在 `CARRY_ACTIVE` 时暂停终端 2（`Ctrl+Z` 或直接 `kill -9`）：确认虚拟机器人检测到 `cmd_age > 150 ms` 自动跌回 `kd=8.0` 软阻尼。

### 2.6 自动提取 `run.npz` 诊断报告

每跑完一个用例，运行分析工具一键生成可粘贴的 Markdown 表格（Round 2 新增分段全链路耗时：`FSM Compute`、`Full 50Hz Loop`、`Async Vision`、`LowState Age`、`TX Watchdog Trips / Write Fails`、`min_pz_active`、`max_ls_dt`）：

```bash
python -u scripts/sim2real/analyze_run_npz.py \
    logs/sim2real/session_<时间戳>/run.npz \
    --sim_truth logs/sim2real/s1_straight_truth.json
```

---

## 阶段 3：实机 PC2 部署 SOP（仅当连接物理 Unitree G1 EDU 时执行）

### 3.1 打包与分发到 PC2

```bash
# 在构建机生成自校验部署包（自动验 Py3.8 AST + 真实 UTC REVISION.txt + SHA256SUMS）
python -u scripts/sim2real/build_g1_runner_bundle.py
scp sim2real/dist/fusion-g1-runner-v35b.tar.gz unitree@<PC2_IP>:~/

# 在 PC2 解压并验签
ssh unitree@<PC2_IP>
tar -xzf ~/fusion-g1-runner-v35b.tar.gz -C ~
cd ~/fusion-g1-runner && sha256sum -c SHA256SUMS
bash run_real.sh preflight
bash run_real.sh check --ddim_steps 4
```

### 3.2 实机必须死守的 12 条安全铁律（`INV-01 ~ INV-12`）

1. **严禁切回 `SelectMode("ai")` 或 `LocoClient.Damp()`**：全程停在底层 Debug 模式，退出保持 100 Hz `kp=0, kd=8.0` 直到人工挂稳吊绳按 `Enter`。
2. **绝不自动进阻尼**：`max_steps` 或 `is_latched` 完成后进入 `SAFE_STAND` 闭环站立，只有 `o` / `L2+B` 或硬生存故障（`|Roll|>45°`, `Pitch<-35°/>95°`, `|qd|>28`, `LowState>100ms`, `NaN`）才进纯阻尼。
3. **龙门架松绳要求**：`GROUND_VERIFY` 通过进入 `SEARCH_AND_STAND` 后，**先预留 40–45 cm 松绳再放箱子**，防止弯腰被吊绳拽倒。
4. **先空场再避障**：Stage A（`R1 ~ R6`）用 `bash run_real.sh session`（关闭避障），全通后再跑 Stage B（`B1 ~ B3`）`bash run_real.sh session-clutter`。
5. **实箱尺寸校准**：若实验室纸箱尺寸与默认 `0.34 × 0.30 × 0.28 m` 不同（例如实测 `35 cm` 高箱），在 `R3` 原地抓放阶段记录实测高度与抓握偏差并在 `sim2real/configs/g1edu_u2_v6_v35b.yaml` 的 `box_spec` 中调整。

---

## 阶段 4：结果回传规范（供主开发机读取并调优）

测试完成后，请直接编辑仓库内的 [docs/TEST_RESULTS_REPORT.md](./TEST_RESULTS_REPORT.md)：
1. 填写测试环境信息（OS、Python 版本、`unitree_sdk2py` / `cyclonedds` / `TensorRT` 版本、是否使用 STL 网格）；
2. 将 `orin_check.py`、`trtexec` 和每个用例（`S1 ~ S5` 及可选 `R1 ~ R6 / B1 ~ B3`）的 `analyze_run_npz.py` 输出表格贴入对应章节；
3. 在 **“异常现象与调优需求”** 一栏写清楚任何晃动、偏位、摔倒、延迟超时、DDS 报错或日志片段；
4. 提交并推送到 GitHub：

```bash
git add docs/TEST_RESULTS_REPORT.md
git commit -m "test(sim2real): add remote SDK-DDS Sim2Sim and deployment test results"
git push origin v2-speed-opt
```

推送后通知主开发机，我将直接拉取 `docs/TEST_RESULTS_REPORT.md` 分析瓶颈并给出下一轮精准调整方案。
