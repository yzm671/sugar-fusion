# SUGAR v3.5b Unitree G1 EDU — 远程 Sim2Sim 与部署测试结果回报单

> **2026-12-26 远程结论 · 暂缓上机**
>
> 按[交接文档](./SIM2SIM_AND_DEPLOY_HANDOFF.md)验证 `v2-speed-opt` 的 [`431bddea13ad`](https://github.com/yzm671/sugar-fusion/commit/431bddea13ad0ea575bd39acf37eca90e9ae64d2)。离线 ONNX 能完成搬运。原版 SDK/DDS 的 S1～S5 全部停在首包同步。使用仅限测试的外部适配后，S5 的三种阻尼保护均有实测证据，S1～S4 仍未完成放箱后自动站稳。部署包通过 SHA-256 校验，但独立解压后无法导入主控。
>
> 本次只运行本机仿真及离线包检查。未连接物理 G1、未向 PC2 分发、未发送实机命令。`R1～R6` 和 `B1～B3` 全部保留 `PENDING_REAL`。

## 0. 主开发机（Windows）离线基线参考（已完成）

- **测试日期**：2026-12-26（commit 基准：`v2-speed-opt`）
- **环境**：Windows 11 / Python 3.11 / `mujoco 4.2.0` / `onnxruntime 1.30.0 (CPU)` / 无 `unitree_sdk2py`
- **已完成离线验证**：
  - 实机退化压测 (`stress_test_sim2real.py`)：**6/6 (100%) PASS**（`24ms + 80/120ms` 延迟、轻箱 `0.40kg`、低摩擦软橡胶手、35cm 高箱 OOD、实体杂物 0 碰撞）
  - Opset-16 ONNX 数值对齐：`tracker` `1.74e-06`、`obs_encoder` `1.19e-06`、`denoiser` `2.15e-06`、4 步 DDIM 轨迹 `3.25e-06`（全图 `trt85_safe=True`, `forbidden=[]`）
  - `orin_check.py --ddim_steps 4`（CPU）：`tracker p99=1.68 ms`、`generator max=19.89 ms`、`astar p50=0.95 ms`、`loop_compute p99=4.37 ms`
  - `test_sim2real_deployment.py`：`TC-01 ~ TC-11` 全通（含零 PyTorch ONNX 闭环 `final_err=5.7 cm`、SHM + 支架倾角标定残差 `0.002°`、双进程 UDP+SHM 联调）

---

## 1. 远程测试主机环境信息

| 字段 | 实测内容 |
| :--- | :--- |
| 日期与执行者 | 2026-12-26，Codex 本地测试，UTC+8 |
| 硬件 | Windows 宿主机，Intel Core i5-10210U，8 个逻辑处理器，WSL2 Linux 开发环境。接电复测与首轮分开报告 |
| OS | Ubuntu 22.04.5 LTS，`6.18.58.1-microsoft-standard-WSL2`，x86_64 |
| Python | 3.10.12，隔离环境 `~/robot/sugar-lab/.venv`。Python 3.8 只做 AST 检查 |
| 运行时 | `numpy 2.2.6`、`scipy 1.15.3`、`PyYAML 6.0.5`、`mujoco 3.5.0`、`onnxruntime 1.22.0` CPU、`onnx 1.19.1` |
| SDK 与 DDS | `unitree_sdk2py 1.0.1`、`cyclonedds 0.10.2`。本地 wheel 缺少的 `crc_amd64.so` 从既有 SDK 补入隔离环境，默认 G1 LowCmd 的 CRC 计算结果为 `4262932383` |
| 渲染与加速 | Mesa `llvmpipe (LLVM 15.0.7, 256 bits)` 软件渲染。无 NVIDIA 设备、TensorRT、`trtexec` 或 `nvidia-smi` |
| 机器人几何 | 主试验使用本机既有 G1 STL，经 `descriptions/robots/g1/meshes` 加载。另用无 STL 的内置 CAD 惯量与几何体做对照。两组结果分列 |
| 纸箱 | 仓库未附带场景所需的箱体文件。用仓库生成器构造默认 `0.34 × 0.30 × 0.28 m`、`0.75 kg` 箱，S3 覆盖为 `0.40 kg`。未下载训练集或权重 |
| 源码 | `431bddea13ad0ea575bd39acf37eca90e9ae64d2`。Linux 测试副本受跟踪代码无改动。只回传本报告 |

### 1.1 从干净仓库复现时的前置条件

交接文档列出的 7 项 `find_spec` 均为 `True`。首次运行离线套件及 `orin_check.py` 时均在导入阶段报 `ModuleNotFoundError: No module named 'torch'`。`policy_runtime` 导入 `scripts.sim2sim.obstacle_planner` 时会先执行 [`sim2sim/__init__.py`](../scripts/sim2sim/__init__.py#L3)，经 `scene_builder → sugar_rl.supermimic → env_bridge` 导入 Torch。测试环境补装 `torch 2.7.0+cpu`，模型推理仍走 ONNX Runtime。

随后 TC-08、TC-11 在 [`scene_builder.py`](../scripts/sim2sim/scene_builder.py#L465) 缺少 `data/CarryBoxUnified/box_spec.json` 及备用目录 `data/OmniCarryBox/` 的几何资产。使用 `trimesh 5.2.5` 和以下命令在空目录生成箱体，核对尺寸与 [`box_spec`](../sim2real/configs/g1edu_u2_v6_v35b.yaml) 一致。该步骤只生成场景资产。

```bash
# Linux 测试副本的仓库根目录，已激活上述环境
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python - <<'PYBOX'
from pathlib import Path
from scripts.sugar_rl.import_carrybox_unified import write_box_assets
box = Path("data/CarryBoxUnified")
box.mkdir(parents=True, exist_ok=False)
write_box_assets(box, {})
PYBOX
python -u tests/test_sim2real_deployment.py
python -u scripts/sim2real/orin_check.py --mode all --ddim_steps 4
```

<details>
<summary>生成箱体与仓库内三个 ONNX 的 SHA-256</summary>

```text
8e91a852d10069991ab12c6f2bbe9461d62530a6a2c1ede6090a7f40d2bbd265  data/CarryBoxUnified/box_spec.json
c7f508aeb7d20f2bf4d4ae24592c1719031ba485de1d63be0e3a5eb7a86ba828  data/CarryBoxUnified/obj_aligned.obj
7b609b9ec22aa920ae8dae9c6050993fec4a8565f3fb5d0b15a5008480691f69  data/CarryBoxUnified/obj_aligned.usda
4dc33eff5b7080d7f24a6e73bd5ccef05969e83bde29d575a502153c706c8897  sim2real/models/v35b_onnx/generator_denoiser.onnx
6de322db18a73a11dfcdb04bb390a302848f5a35ca81323e30da2d7cdf4fc470  sim2real/models/v35b_onnx/generator_obs_encoder.onnx
e2ed5b5ccdacfa548787ea03b921306898310652be404fac6f818b0d66c2f4a2  sim2real/models/v35b_onnx/tracker.onnx
```

</details>

## 2. 阶段 1 · 离线自检与 TensorRT 8.5.2 FP16

### 2.1 离线部署与安全不变量

| 检查项 | 结果 | 关键数据 |
| :--- | :---: | :--- |
| `tests/test_sim2real_deployment.py`，STL | **FAIL** | 补齐依赖与资产后，三次完整套件均 7/8 个方法通过。TC-01～10 通过，TC-11 失败 |
| 同一套件，内置几何，接电 | **PASS** | `LP_NUM_THREADS=2`，8/8 个方法覆盖 TC-01～11，23.474 s。TC-11 算力和搬运完成度另行判断 |
| `orin_check.py --mode all --ddim_steps 4` | **PASS** | 接电后 5/5 次独立运行通过。3 张图均 opset 16、`trt85_safe=True`、`forbidden=[]` |
| `trtexec` 编译 `tracker.onnx` FP16 | **SKIP** | 无 TensorRT 与 NVIDIA 设备，GPU median / p99 无数据 |
| `trtexec` 编译 `generator_obs_encoder.onnx` FP16 | **SKIP** | 同上，未生成 engine |
| `trtexec` 编译 `generator_denoiser.onnx` FP16 | **SKIP** | 同上，未测 FP16 精度或延迟 |

| 编号 | 核验结果 |
| :--- | :--- |
| TC-01 | Python 3.8 AST 检查通过，`orin_check` 扫描 14 个脚本 |
| TC-02～07 | 硬故障与统一阻尼、地面标定与状态切换、最小搬距、挪箱重取、暂停、异步规划互斥、急停及记录断言均通过 |
| TC-08 | STL 三次均 `latched=True`，679 步，最低骨盆 0.432 m，箱心最高 0.726 m，误差 **2.5 cm**。内置几何 667 步，0.442 m、0.699 m、**8.4 cm**，也完成放箱锁定 |
| TC-09 | 补齐资产后的三轮 STL 测试主循环 p99 为 9.068 / 6.678 / 8.529 ms。内置几何为 6.438 ms。临时打包及校验断言通过，独立运行见第 5 节 |
| TC-10 | SHM 二进制往返通过。无噪声地面恢复 `(+1.30°, +5.52°, 0.00°)`，倾角残差 0.002°，高度约 0 mm |
| TC-11 | STL 三次完整套件均只有 6 步，`PRE_HANGING → DAMPING_FAULT`，无 `GROUND_VERIFY`。内置几何完整套件到达 `CARRY_ACTIVE`，275 步，规划 3/3，主动控制最低骨盆 0.734 m，计算 p99 **19.08 ms**，超出 14 ms 预算 |

[TC-11 的断言](../tests/test_sim2real_deployment.py#L605)检查进入搬运、收到命令、规划交付及主动控制最低骨盆高度。该例采用 UDP、噪声 0.5，未要求完整放箱、`SAFE_STAND` 或 p99 达标。TC-08 以真值闭环运行，目标 x=1.85 m。S1 以视觉、LIO 和双进程通信闭环运行，仿真真值目标 x=1.80 m。

**TC-11 重复性**　接电后按相同 `LP_NUM_THREADS=2`（表中 LP=2）做了配对复测，单项命令为 `python -u tests/test_sim2real_deployment.py TestSim2RealDeployment.test_tc11_dual_process_virtual_g1_udp_shm_end_to_end`。同一 STL 配置单项测试一过一败，通过的运行也超出 14 ms。

| 运行条件 | TC-11 断言 | 步数 | 计算 p99 (ms) | 规划请求/交付 | 主动最低骨盆 (m) | 最后记录状态 |
| :--- | :---: | ---: | ---: | :---: | ---: | :--- |
| STL 首轮 | FAIL | 6 | 7.75 | 0/0 | 0.760 | `DAMPING_FAULT` |
| STL 接电 | FAIL | 6 | 19.60 | 0/0 | 0.760 | `DAMPING_FAULT` |
| STL 接电 LP=2 | FAIL | 6 | 7.85 | 0/0 | 0.760 | `DAMPING_FAULT` |
| 内置接电 LP=2 | PASS | 275 | 19.08 | 3/3 | 0.734 | `CARRY_ACTIVE` |
| STL 单项 1 | FAIL | 59 | 21.45 | 0/0 | 0.750 | `DAMPING_FAULT` |
| 内置单项 1 | PASS | 223 | 32.56 | 2/2 | 0.701 | `SEARCH_AND_STAND` |
| STL 单项 2 | PASS | 259 | 38.92 | 4/4 | 0.750 | `CARRY_ACTIVE` |
| 内置单项 2 | PASS | 237 | 15.35 | 3/3 | 0.732 | `CARRY_ACTIVE` |

### 2.2 算力及算子检查

下表是开发机 CPU 上的独立进程结果，单位 ms。硬预算为 tracker p99 < 6.0、generator max < 120.0、loop p99 < 14.0。首次排查资产缺失时，套件内 TC-09 曾测得 loop p99 14.223 ms 超限，同期独立检查为 13.955 ms。接电复测保留全部五轮。

| 轮次 | Tracker p50 / p99 | Generator p50 / max | A* p50 | Loop p50 / p99 | 判定 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| 补资产后首轮 | 2.057 / 5.181 | 21.15 / 32.71 | 2.092 | 9.156 / 12.829 | PASS |
| 接电 1 | 1.548 / 2.170 | 18.42 / 24.31 | 1.839 | 4.786 / 7.602 | PASS |
| 接电 2 | 1.452 / 3.130 | 18.66 / 22.16 | 1.933 | 4.416 / 6.707 | PASS |
| 接电 3 | 1.255 / 1.914 | 17.49 / 22.24 | 1.713 | 4.263 / 6.115 | PASS |
| 接电 4 | 1.237 / 1.968 | 17.79 / 20.88 | 1.711 | 4.285 / 7.001 | PASS |
| 接电 5 | 1.283 / 1.993 | 18.51 / 22.49 | 1.697 | 4.334 / 6.908 | PASS |

<details>
<summary>orin_check.py 原始输出 · 接电第 1 轮，末尾两行是脚本打印的命令提示</summary>

```text
[PREFLIGHT] Py3.8 AST: checked=14 ok=True
[ORIN_CHECK] Metrics: {"ddim_steps": 4, "tracker_p50_ms": 1.548, "tracker_p99_ms": 2.17, "generator_p50_ms": 18.42, "generator_max_ms": 24.31, "astar_p50_ms": 1.839, "loop_compute_p50_ms": 4.786, "loop_compute_p99_ms": 7.602}
  ONNX tracker                | opset=16 | trt85_safe=True | forbidden=[]
  ONNX generator_obs_encoder  | opset=16 | trt85_safe=True | forbidden=[]
  ONNX generator_denoiser     | opset=16 | trt85_safe=True | forbidden=[]
[ORIN_CHECK] OFFLINE CHECK PASSED!
  PC2 TensorRT 8.5.2 FP16 build commands:
    trtexec --onnx=sim2real/models/v35b_onnx/generator_obs_encoder.onnx --saveEngine=sim2real/models/v35b_trt_fp16/obs_encoder_fp16.engine --fp16
    trtexec --onnx=sim2real/models/v35b_onnx/generator_denoiser.onnx --saveEngine=sim2real/models/v35b_trt_fp16/denoiser_fp16.engine --fp16
```

</details>

三张图另通过 `onnx.checker.check_model(full_check=True)`。观测编码器使用直行与 90° 合法 6D 旋转时输出均为有限值。单独注入非法全零箱体或目标旋转时，`obs_tokens` 中有 256/1024 个非有限值。建议入口对退化旋转做显式检查。实际落盘的 `run.npz` 数值字段均为有限值，未据此推断运行故障。

## 3. 阶段 2 · 双进程 SDK2 CycloneDDS 与 UDP Sim2Sim

**原版 SDK/DDS 结果为 0/5**。按[交接文档第 2 阶段](./SIM2SIM_AND_DEPLOY_HANDOFF.md) 的 S1→S5 顺序运行。双方均指定 `domain=1`、`lo`，仿真启用 STL 和 `--viewer`，Gemini 335 经 SHM，Mid-360S 走 `127.0.0.1:28510`，相机默认 424×240，`noise_scale=1.0`、`action_delay_ms=12.0`、`seed=42`。S1、S3、S5 真值起点 / 目标 XY 为 (0.90, 0) / (1.80, 0) m，S2、S4 为 (0.95, 0.20) / (1.85, 0.20) m，初始偏航 90°。各例独立保存日志。原版首包等待额外设置 `--max_sim_sec 10` 以给无响应运行设定上限。

| 用例 | 场景和预期操作 | 结果 | 相机帧数 / 实际 Hz | 收到 LowCmd | 控制器结果 |
| :--- | :--- | :---: | ---: | :---: | :--- |
| **S1** | `straight`，前移 0.90 m | FAIL | 82 / 5.03 | 否 | 首个 LowState 超时，无 `run.npz` |
| **S2** | `rot90`，注入 (+1.30°, +5.52°) 后按 `c` | FAIL | 86 / 5.01 | 否 | 首个 LowState 超时，无 `run.npz` |
| **S3** | 0.40 kg，持箱 `p` 暂停 3 s 后恢复 | FAIL | 79 / 5.13 | 否 | 首个 LowState 超时，无 `run.npz` |
| **S4** | `rot90 --clutter`，`--enable_avoidance` | FAIL | 81 / 5.27 | 否 | 首个 LowState 超时，无 `run.npz` |
| **S5** | `o` 与超时阻尼保护 | FAIL | 81 / 5.30 | 否 | 首个 LowState 超时，无 `run.npz` |

五例均未开始执行 `PRE_HANGING` 控制步。超时发生在保存黑匣子的 `try/finally` 之前，因此没有可用的控制步、最低主动骨盆高度、落点、抖动或 p99。仿真端仍在吊挂，初始的 90 cm 偏差与 0 碰撞不能用于验收。

```text
selected interface "lo" is not multicast-capable: disabling multicast
[5_session] Waiting for first valid LowState frame...
RuntimeError: Timed out waiting for initial LowState packet!
```

### 3.1 传输排查及补充用例

- **UDP 回退**按文档替换双方 transport，关闭 viewer，主控与仿真均直接运行原版脚本。首轮 STL 的 S1～S5 均同步成功，但均从 `PRE_HANGING` 进入 `DAMPING_FAULT`，LowState 超时依次为 100.0、100.0、102.6、100.0、100.2 ms。输出只有一位小数，等于阈值的显示来自舍入。接电后另用 `LP_NUM_THREADS=2` 重跑全组。
- **DDS 对照**仅在测试机的外部启动器中保留 SDK 通道并返回其真实 CycloneDDS `DataReader`。只处理 reader 时 S1 等待 24 s 仍未同步。只配置回环单播且保持 SDK 返回值不变时，S1 等待 10 s 仍未同步。两项同时启用后收发双向打通。首个内置几何对照运行 23 步后发生 `lowstate_timeout(103.4ms>100.0ms)`。
- **补充 DDS**使用 `lo`，域 1，双方参与者索引 0/1，单播 peer 为 `127.0.0.1:7662` 和 `127.0.0.1:7660`，禁用组播，`MaxMessageSize=1200B`、`FragmentSize=1024B`。无 viewer，`LP_NUM_THREADS=2`。记录 FSM、发送线程与 MuJoCo 执行器，未改策略、物理时钟、延迟或安全阈值。观察器本身有计时开销，结果只作为诊断证据。
- **输入与结束**在首帧同步约 2.65 s 后通过 stdin 发送 Enter。S2 在地面校验后约 1 s 输入 `c`，归档生成的 YAML 并在下一例前清除。S3 达到持箱条件后输入 `p`，3 s 后再次 `p`。达到保护状态后按 Enter 保存。持续未完成的用例在同步后 55 s 输入 `o` 结束。`operator_o_key` 只表示本次退出原因。

以下列出仿真最终位置，可能包含阻尼后继续运动。`min_pz` 依次为全程 / 主动控制最低骨盆高度，主动控制指已解除吊挂且命令最大 kp > 10。碰撞统计为至少包含一次杂物接触的 2 ms 物理子步数。`p99` 是分析器的 FSM 计算时间，踝抖动目标 < 0.50°。S5 只评安全响应。

#### A · 原版 UDP，接电，STL，424×240

| 用例 | 结果 | min_pz 全程 / 主动 (m) | 箱心最高 (m) | 最终 XY (cm) / C2 (°) | 接触子步 | p99 (ms) / 踝抖动 (°) | 现象 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **S1** | FAIL | 0.2581 / 0.4007 | 0.2770 | 91.91 / 4.65 | 0 | 10.726 / 0.389 | 两次进入搬运，LowState 113.4 ms |
| **S2** | FAIL | 0.7600 / 0.7600 | 0.1400 | 90.00 / 90.00 | 0 | 4.299 / 0.000 | 首次校验前 LowState 100.0 ms |
| **S3** | FAIL | 0.3775 / 0.4293 | 0.1409 | 88.54 / 0.75 | 0 | 14.372 / 0.390 | 未到持箱暂停，LowState 119.1 ms |
| **S4** | FAIL | 0.7600 / 0.7600 | 0.1400 | 90.00 / 90.00 | 0 | 4.502 / 0.000 | 吊挂中 LowState 100.0 ms |
| **S5** | 记录阻尼 | 0.6856 / 0.7508 | 0.1400 | — | 0 | 9.037 / 0.100 | `CARRY_ACTIVE → DAMPING_HOLD`，未附加增益探针 |

#### B · 适配后 DDS，接电，STL，424×240

| 用例 | 结果 | min_pz 全程 / 主动 (m) | 箱心最高 (m) | 最终 XY (cm) / C2 (°) | 接触子步 | p99 (ms) / 踝抖动 (°) | 现象 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **S1** | FAIL | 0.1553 / 0.3794 | 0.1401 | 88.63 / 0.55 | 0 | 13.451 / 0.495 | LowState 102.9 ms |
| **S2** | FAIL | 0.6643 / 0.7216 | 0.1401 | 89.35 / 89.89 | 0 | 27.363 / 0.387 | 标定 0.2351° / 8.31 mm，LowState 111.8 ms |
| **S3** | FAIL | 0.7106 / 0.7501 | 0.1400 | 90.00 / 0.00 | 0 | 16.939 / 0.066 | 未到持箱暂停，LowState 122.3 ms |
| **S4** | FAIL | 0.6969 / 0.7512 | 0.1400 | 90.00 / 90.00 | 0 | 18.565 / 0.073 | 最多确认 3 个障碍，LowState 111.0 ms |
| **S5** | PASS¹ | 0.6966 / 0.7506 | 0.1400 | — | 0 | 11.242 / 0.069 | `o` 当帧阻尼，另两次注入前已超时 |

#### C · 适配后 DDS，接电，内置几何，424×240

| 用例 | 结果 | min_pz 全程 / 主动 (m) | 箱心最高 (m) | 最终 XY (cm) / C2 (°) | 接触子步 | p99 (ms) / 踝抖动 (°) | 现象 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **S1** | FAIL | 0.1091 / 0.1259 | 0.4155 | 205.54 / 31.81 | 0 | 21.278 / 0.743 | Pitch −38.0° 保护，踝抖动超标 |
| **S2** | FAIL | 0.1635 / 0.1635 | 0.1423 | 89.67 / 77.88 | 0 | 10.932 / 0.456 | 标定 0.1945° / 4.64 mm，Roll +49.4° 保护 |
| **S3** | FAIL | 0.1625 / 0.4222 | 0.2204 | 65.55 / 3.00 | 0 | 13.711 / 0.600 | 未达到暂停条件，Roll +45.2° 保护 |
| **S4** | FAIL | 0.6207 / 0.7188 | 0.1400 | 90.00 / 90.00 | 0 | 14.964 / 0.281 | 确认 3 个障碍，丢箱后搜索，未抱起 |
| **S5** | PASS¹ | 0.6281 / 0.7486 | 0.1400 | — | 0 | 12.259 / 0.091 | `o`、发送超时和进程暂停保护均验证 |

#### D · 适配后 DDS，内置几何，212×120

为降低软件渲染开销，仿真端额外设置 `--render_width 212 --render_height 120`。S1 在电池供电时运行，后续为接电。降低分辨率会改变视觉观测，不能直接外推至全分辨率或 PC2。

| 用例 | 结果 | min_pz 全程 / 主动 (m) | 箱心最高 (m) | 最终 XY (cm) / C2 (°) | 接触子步 | p99 (ms) / 踝抖动 (°) | 现象 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **S1** | FAIL | 0.1504 / 0.4313 | 0.4099 | 104.80 / 2.44 | 0 | 30.442 / 0.147 | 丢箱后重试，观察期结束仍未站稳锁定 |
| **S2** | FAIL | 0.4228 / 0.4327 | 0.6603 | 11.62 / 1.10 | 0 | 17.039 / 0.301 | 标定 0.1768° / 3.20 mm，未锁定 |
| **S3** | FAIL | 0.3038 / 0.3526 | 0.6490 | 18.94 / 8.84 | 0 | 12.032 / 0.212 | 暂停期未掉箱，恢复后 Roll +52.1° 保护 |
| **S4** | FAIL | 0.1309 / 0.4510 | 0.1400 | 90.00 / 90.00 | 519 | 35.009 / 0.264 | 确认峰值 5，未抱起，Roll +47.0° 保护 |
| **S5** | PASS¹ | 0.5994 / 0.7490 | 0.1400 | — | 0 | 8.244 / 0.062 | `o`、发送超时和进程暂停保护均验证 |

¹ PASS 仅指对应补充条件下触发的保护项。B 组 S5 的两次卡顿试验在注入前即因 LowState 超时 100.5 / 116.4 ms 中止，仅 `o` 子项有结论。原版 DDS 的 S5 仍未通过。

### 3.2 S5 增益与超时验证

按 `o` 前一帧均处于 `CARRY_ACTIVE`。记录键值的同一帧即转入 `DAMPING_HOLD`，29 关节全部 `kp=0, kd=8`。以下时间起点为 FSM 读到按键的该次调用，终点分别为首次调用发送函数、首次观察到虚拟执行器使用该增益。计时包含调度、传输及仿真延迟，不代表实机响应时间。

| 组别 | 按键帧（从 1 计） | 首次发送调用 (ms) | 虚拟执行器生效 (ms) |
| :--- | ---: | ---: | ---: |
| B · STL，424×240 | 258 | 4.604 | 83.737 |
| C · 内置，424×240 | 254 | 7.905 | 19.775 |
| D · 内置，212×120 | 340 | 6.666 | 37.629 |

| 独立故障注入 | C · 内置，424×240 | D · 内置，212×120 |
| :--- | :--- | :--- |
| 仅阻塞控制计算线程 240 ms，TX 线程继续工作 | 首个超时 TX 的命令年龄 124.847 ms | 126.492 ms |
| 暂停本机仿真主控整个进程 `SIGSTOP → SIGCONT` | 暂停 481.196 ms | 暂停 485.557 ms |
| 桥端首次检测到命令年龄 > 150 ms | 172.685 ms | 152.136 ms |
| 桥端执行器切至阻尼时的命令年龄 | 181.690 ms | 168.133 ms |

发送端阈值为 120 ms，两轮首次超时均落在注入时段内。整进程暂停时桥端独立保护，两轮均在发现超时后 **6 个物理子步**施加阻尼，吻合默认 12 ms 仿真动作延迟。实测发送端或接收端相应 29 关节增益最小值与最大值均为 `kp=0, kd=8`。两种注入恢复后再输入 `o` 退出保存，分析器的退出原因不能替代超时触发记录。

### 3.3 `analyze_run_npz.py` 原始诊断

```bash
# Linux 仓库根目录，以本机归档的 D 组 S3 为例
CASE_DIR="$HOME/robot/sugar-lab/results/dds_212/s3"
python -u scripts/sim2real/analyze_run_npz.py "$CASE_DIR/session_20261226-194444/run.npz" --sim_truth "$CASE_DIR/s3_light_pause_truth.json"
```

阶段 2 共独立启动双进程 43 次，36 次生成 NPZ，逐次关联同一轮真值并运行分析器。5 次原版 DDS 和 2 次首包排查无 NPZ。下方保留所有已生成表格，以运行组、会话目录及真值文件对应。`-1.0 cm` 表示无有效搬运距离，`Duration` 取自 LowState 时间戳，首包后立即超时可能显示 0 s。

<details>
<summary>原版 UDP · 首轮 STL · 424×240（5 份）</summary>

**S1** · `session_20261226-193631/run.npz` · `s1_straight_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `12` steps (`0.12 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(100.0ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `3.40 / 9.44 / 9.85 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `0.00 rad/s` / `0.000 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.000 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.760m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

---

**S2** · `session_20261226-193847/run.npz` · `s2_rot90_calib_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `7` steps (`0.02 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(100.0ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.22 / 5.50 / 5.51 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `0.00 rad/s` / `0.000 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.000 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.760m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=90.0deg`, `clutter_contacts=0`

---

**S3** · `session_20261226-193905/run.npz` · `s3_light_pause_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `6` steps (`0.00 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(102.6ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `6.80 / 8.49 / 8.56 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `0.00 rad/s` / `0.000 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.000 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.760m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

---

**S4** · `session_20261226-193923/run.npz` · `s4_clutter_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `24` steps (`0.36 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(100.0ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `3.19 / 5.53 / 6.05 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `0.00 rad/s` / `0.000 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.000 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.760m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=90.0deg`, `clutter_contacts=0`

---

**S5** · `session_20261226-193939/run.npz` · `s5_estop_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `7` steps (`0.02 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(100.2ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `8.67 / 20.27 / 20.55 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `0.00 rad/s` / `0.000 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.000 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.760m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

</details>

<details>
<summary>A · 原版 UDP · 接电 STL · 424×240（5 份）</summary>

**S1** · `session_20261226-195210/run.npz` · `s1_straight_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `759` steps (`18.39 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(113.4ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.31 / 10.73 / 30.06 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `11 / 10` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `3.92 rad/s` / `1.335 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.389 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `72.7 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.258m`, `max_obj_z=0.277m`, `final_err=91.9cm`, `c2_err=4.7deg`, `clutter_contacts=0`

---

**S2** · `session_20261226-195858/run.npz` · `s2_rot90_calib_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `56` steps (`1.00 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(100.0ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `1.66 / 4.30 / 5.36 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `0.00 rad/s` / `0.000 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.000 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.760m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=90.0deg`, `clutter_contacts=0`

---

**S3** · `session_20261226-195919/run.npz` · `s3_light_pause_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `422` steps (`10.66 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(119.1ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `5.26 / 14.37 / 28.02 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `7 / 7` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `4.81 rad/s` / `1.465 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.390 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `80.9 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.378m`, `max_obj_z=0.141m`, `final_err=88.5cm`, `c2_err=0.8deg`, `clutter_contacts=0`

---

**S4** · `session_20261226-195930/run.npz` · `s4_clutter_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `100` steps (`1.88 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(100.0ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `1.77 / 4.50 / 6.17 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `0.00 rad/s` / `0.000 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.000 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.760m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=90.0deg`, `clutter_contacts=0`

---

**S5** · `session_20261226-195944/run.npz` · `s5_estop_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `225` steps (`4.75 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `1.64 / 9.04 / 33.81 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.79 rad/s` / `0.590 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.100 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.686m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

</details>

<details>
<summary>B · 适配 DDS · 接电 STL · 424×240（7 份）</summary>

**S1** · `session_20261226-195501/run.npz` · `s1_straight_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `466` steps (`11.56 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(102.9ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.17 / 13.45 / 28.73 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `9 / 9` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `7.60 rad/s` / `1.179 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.495 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `80.4 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.155m`, `max_obj_z=0.140m`, `final_err=88.6cm`, `c2_err=0.6deg`, `clutter_contacts=0`

---

**S2** · `session_20261226-195520/run.npz` · `s2_rot90_calib_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `445` steps (`9.61 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(111.8ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.32 / 27.36 / 44.00 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `5 / 5` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `3.32 rad/s` / `0.767 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.387 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `86.1 cm` / `0.01` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.664m`, `max_obj_z=0.140m`, `final_err=89.3cm`, `c2_err=89.9deg`, `clutter_contacts=0`

---

**S3** · `session_20261226-195535/run.npz` · `s3_light_pause_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `208` steps (`4.20 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(122.3ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `1.44 / 16.94 / 29.02 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.82 rad/s` / `0.406 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.066 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.711m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

---

**S4** · `session_20261226-195547/run.npz` · `s4_clutter_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `176` steps (`3.59 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(111.0ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `1.46 / 18.57 / 29.02 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.86 rad/s` / `0.402 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.073 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `3` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.697m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=90.0deg`, `clutter_contacts=0`

---

**S5** · `session_20261226-195601/run.npz` · `s5_estop_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `258` steps (`5.44 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `2.34 / 11.24 / 27.44 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.88 rad/s` / `0.517 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.069 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.8 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.697m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

---

**S5 整进程暂停试验** · `session_20261226-195953/run.npz` · `s5stall_stall_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `14` steps (`0.16 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(100.5ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `3.89 / 5.72 / 5.92 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `0.00 rad/s` / `0.000 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.000 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.760m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

---

**S5 控制线程暂停试验** · `session_20261226-200007/run.npz` · `s5tx_tx_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `189` steps (`3.90 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(116.4ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `1.52 / 17.87 / 31.26 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.93 rad/s` / `0.363 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.079 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.714m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

</details>

<details>
<summary>C · 适配 DDS · 接电内置几何 · 424×240（7 份）</summary>

**S1** · `session_20261226-195628/run.npz` · `s1_straight_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `482` steps (`19.25 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `pitch_exceeded(-38.0deg)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.94 / 21.28 / 51.81 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `9 / 9` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `9.44 rad/s` / `1.284 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.743 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `73.1 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.109m`, `max_obj_z=0.415m`, `final_err=205.5cm`, `c2_err=31.8deg`, `clutter_contacts=0`

---

**S2** · `session_20261226-195649/run.npz` · `s2_rot90_calib_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `455` steps (`13.02 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(49.4deg)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.89 / 10.93 / 49.50 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `7 / 7` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `6.99 rad/s` / `1.269 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.456 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `83.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.164m`, `max_obj_z=0.142m`, `final_err=89.7cm`, `c2_err=77.9deg`, `clutter_contacts=0`

---

**S3** · `session_20261226-195710/run.npz` · `s3_light_pause_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `434` steps (`12.99 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(45.2deg)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.98 / 13.71 / 31.49 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `6 / 6` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `3.51 rad/s` / `1.278 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.600 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `72.8 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.163m`, `max_obj_z=0.220m`, `final_err=65.5cm`, `c2_err=3.0deg`, `clutter_contacts=0`

---

**S4** · `session_20261226-195812/run.npz` · `s4_clutter_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `2230` steps (`55.01 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `5.97 / 14.96 / 47.69 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `26 / 26` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `4.32 rad/s` / `0.991 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.281 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `76.6 cm` / `0.01` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `3` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.621m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=90.0deg`, `clutter_contacts=0`

---

**S5** · `session_20261226-195826/run.npz` · `s5_estop_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `254` steps (`5.74 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `2.33 / 12.26 / 39.30 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.62 rad/s` / `0.574 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.091 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.628m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

---

**S5 整进程暂停试验** · `session_20261226-200120/run.npz` · `s5stall_stall_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `250` steps (`6.11 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `2.42 / 15.62 / 46.76 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `1 / 1` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.63 rad/s` / `0.661 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.365 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.9 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.586m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

---

**S5 控制线程暂停试验** · `session_20261226-200133/run.npz` · `s5tx_tx_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `253` steps (`5.81 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `2.26 / 8.41 / 33.11 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `1 / 1` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.63 rad/s` / `0.677 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.196 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.7 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.607m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

</details>

<details>
<summary>D · 适配 DDS · 内置几何 · 212×120（7 份）</summary>

**S1** · `session_20261226-194215/run.npz` · `s1_straight_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `1925` steps (`55.02 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `6.78 / 30.44 / 109.30 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `58 / 57` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `3.38 rad/s` / `1.192 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.147 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `85.2 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.150m`, `max_obj_z=0.410m`, `final_err=104.8cm`, `c2_err=2.4deg`, `clutter_contacts=0`

---

**S2** · `session_20261226-194346/run.npz` · `s2_rot90_calib_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `2160` steps (`55.01 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.96 / 17.04 / 40.33 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `61 / 61` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `7.54 rad/s` / `1.027 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.301 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `6.6 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.423m`, `max_obj_z=0.660m`, `final_err=11.6cm`, `c2_err=1.1deg`, `clutter_contacts=0`

---

**S3** · `session_20261226-194444/run.npz` · `s3_light_pause_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `2262` steps (`50.68 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> CARRY_ACTIVE -> PAUSED_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(52.1deg)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.72 / 12.03 / 41.87 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `33 / 33` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `11.25 rad/s` / `1.558 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.212 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `11.5 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.304m`, `max_obj_z=0.649m`, `final_err=18.9cm`, `c2_err=8.8deg`, `clutter_contacts=0`

---

**S4** · `session_20261226-194526/run.npz` · `s4_clutter_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `1408` steps (`33.97 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(47.0deg)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `6.67 / 35.01 / 111.52 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `32 / 31` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `4.46 rad/s` / `1.087 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.264 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `73.1 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `5` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.131m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=90.0deg`, `clutter_contacts=519`

---

**S5** · `session_20261226-194540/run.npz` · `s5_estop_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `340` steps (`6.80 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.16 / 8.24 / 32.18 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.62 rad/s` / `0.561 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.062 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.5 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.599m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

---

**S5 整进程暂停试验** · `session_20261226-194554/run.npz` · `s5stall_stall_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `291` steps (`6.55 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.26 / 19.30 / 504.28 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `1 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.51 rad/s` / `0.569 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.196 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.587m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

---

**S5 控制线程暂停试验** · `session_20261226-194609/run.npz` · `s5tx_tx_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `323` steps (`6.74 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.64 / 9.44 / 30.97 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `1 / 1` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.80 rad/s` / `0.656 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.229 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.4 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.581m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

</details>

<details>
<summary>D 组 S4 复测 · 记录接触对 · 212×120（1 份）</summary>

**S4** · `session_20261226-200236/run.npz` · `s4_clutter_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `2589` steps (`55.01 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `6.17 / 18.95 / 35.77 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `25 / 23` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `3.74 rad/s` / `0.793 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.134 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `86.6 cm` / `0.01` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `3` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.556m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=90.0deg`, `clutter_contacts=226`

</details>

<details>
<summary>适配 DDS 首次同步对照 · 内置几何 · 424×240（1 份）</summary>

**S1** · `session_20261226-193809/run.npz` · `s1_straight_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `23` steps (`0.34 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(103.4ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `7.79 / 18.32 / 19.01 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `0.00 rad/s` / `0.000 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.000 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.760m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

</details>

<details>
<summary>原版 UDP 首轮对照 · 内置几何 · 424×240（1 份）</summary>

**S1** · `session_20261226-193647/run.npz` · `s1_straight_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `37` steps (`0.62 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowstate_timeout(100.1ms>100.0ms)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `7.09 / 17.96 / 18.33 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `0.00 rad/s` / `0.000 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.000 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.760m`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`

</details>

<details>
<summary>原版 UDP 接电对照 · 内置几何 · 424×240（1 份）</summary>

**S1** · `session_20261226-195227/run.npz` · `s1_straight_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `352` steps (`8.50 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(-46.5deg)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `4.16 / 17.54 / 61.21 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `5.22 rad/s` / `0.879 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.440 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `76.4 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.118m`, `max_obj_z=0.142m`, `final_err=82.3cm`, `c2_err=2.1deg`, `clutter_contacts=0`

</details>

<details>
<summary>UDP 观察对照 · 内置几何 · 212×120（1 份）</summary>

**S1** · `session_20261226-194058/run.npz` · `s1_straight_truth.json`

### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `838` steps (`25.13 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(-46.8deg)` | Empty or operator `o`/`L2+B` |
| Loop Compute (`p50 / p99 / max`) | `8.60 / 28.74 / 65.64 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Async Planner (`req / delivered`) | `9 / 9` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `9.66 rad/s` / `1.783 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.321 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `74.3 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pelvis_z=0.162m`, `max_obj_z=0.370m`, `final_err=129.7cm`, `c2_err=44.4deg`, `clutter_contacts=0`

</details>

---

## 4. 阶段 3：物理 Unitree G1 EDU PC2 实机验证记录（如有实机时填写，否则保持 `PENDING_REAL`）

| 验收项 | 阶段 | 状态 (`PASS/FAIL/PENDING_REAL`) | 实测现象与关键数值 | `run.npz` 文件名 |
| :--- | :---: | :---: | :--- | :--- |
| **R1** 悬空软启动 + `o` / `L2+B` 阻尼退出 | Stage A | `PENDING_REAL` | | |
| **R2** 落地闭环站立 + 按 `c` 标定 `gemini335_calib.yaml` | Stage A | `PENDING_REAL` | | |
| **R3** 原地近距抓放（实箱尺寸/高度/被动橡胶手夹持检验） | Stage A | `PENDING_REAL` | 实箱尺寸及质量待测 | |
| **R4** 空场直行搬运 (`--move_xy 0.90 0`) | Stage A | `PENDING_REAL` | | |
| **R5** 旋转箱 / 侧向箱搬运 (`45° / 90°`) | Stage A | `PENDING_REAL` | | |
| **R6** 接近途中挪箱重锚 + 遮挡重获取 + 持箱 `p` 暂停 | Stage A | `PENDING_REAL` | | |
| **B1** 单障碍物侧向避障 (`session-clutter`) | Stage B | `PENDING_REAL` | | |
| **B2** 路径阻挡绕行搬运 | Stage B | `PENDING_REAL` | | |
| **B3** 多杂物连续多轮搬运 | Stage B | `PENDING_REAL` | | |

---

## 5. 异常现象、证据与调优建议

### 5.1 先解决原版 DDS 首包与部署包导入

1. **SDK 读端返回值**。本机 `unitree_sdk2py/core/channel.py:172–173` 的 `Channel.SetReader` 只初始化内部 reader，返回 `None`。[主控](../scripts/sim2real/deploy_g1_onboard.py#L484) 和[虚拟桥](../scripts/sim2real/virtual_g1_sim_bridge.py#L129) 都把返回值保存为 reader。两端在 [LowState](../scripts/sim2real/deploy_g1_onboard.py#L524) 和 [LowCmd](../scripts/sim2real/virtual_g1_sim_bridge.py#L195) 路径遇到空值便跳过 `take(8)`。建议按 SDK 公开接口保留通道并验证非阻塞读取行为，单独测试双向首包、无数据返回及关闭流程。对不支持组播的 WSL 回环补充显式单播配置。外部适配使用了私有对象，只用于隔离故障。
2. **独立部署包导入失败**。本地执行 `build_g1_runner_bundle.py`，得到 24 个文件，53.43 MiB，`REVISION.txt` 记录 `431bddea13ad`，`sha256sum -c SHA256SUMS` 为 23/23 OK。压缩包 SHA-256 为 `8badfeb83ed254327aad56eaebb91b2852df8a7dc89b5810207d908bd3e10e4e`。在源树外解压，清空 `PYTHONPATH`，`FUSION_PY` 指向本次虚拟环境。以下三条命令分别返回 1，均未进入运行阶段。

```bash
bash run_real.sh preflight
bash run_real.sh check --ddim_steps 4
python scripts/sim2real/deploy_g1_onboard.py --help
```

```text
policy_runtime.py:40 → scripts.sim2sim.obstacle_planner
scripts/sim2sim/__init__.py:3 → from .scene_builder import ...
ModuleNotFoundError: No module named 'scripts.sim2sim.scene_builder'
```

[打包文件列表](../scripts/sim2real/build_g1_runner_bundle.py#L35)包含 `sim2sim/__init__.py` 与 `obstacle_planner.py`，未包含 `scene_builder.py`。独立临时副本只将 `sim2sim/__init__.py` 中的场景导入改为按需加载，并禁止导入 `torch/mujoco/sugar_rl`，`orin_check.py --help` 和主控 `--help` 均返回 0。这个对照只验证导入链。建议在构建测试中从仓库外解压后实际执行上述三条命令，并在目标平台另验 Python 3.8 和 TensorRT。

### 5.2 记录完整控制周期和渲染阻塞

[主循环](../scripts/sim2real/deploy_g1_onboard.py#L1447)先读取 DDS、LIO、键值并执行 `poll_detection`，之后进入 [`fsm.step` 的计时区](../scripts/sim2real/deploy_g1_onboard.py#L937)。`run.npz` 的 `compute_ms` 不包括前述操作、命令提交或等待。仿真侧[每 17 个物理子步同步渲染深度与 RGB](../scripts/sim2real/virtual_g1_sim_bridge.py#L481)。名义 500 Hz 是仿真步长，实测以墙钟时间统计如下。

| 运行 | 物理步/s | 相机帧/s | 控制记录/s | TX 调用/s | 计算 p99 (ms) | FSM 起点间隔 p99 (ms) | TX 超时段数 / 超时发送次数 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B · S1 | 186.8 | 11.04 | 40.22 | 99.99 | 13.451 | 164.496 | 7 / 66 |
| C · S1 | 264.9 | 15.62 | 24.99 | 99.95 | 21.278 | 236.004 | 35 / 217 |
| D · S2 | 348.7 | 20.52 | 39.25 | 99.93 | 17.039 | 129.071 | 25 / 63 |
| D · S3 | 367.7 | 21.64 | 44.61 | 99.99 | 12.032 | 94.292 | 14 / 71 |
| D · S4 复测 | 281.1 | 16.55 | 47.05 | 99.72 | 18.953 | 42.588 | 0 / 0 |

- B 组 S1 的 179 个含相机发布的相邻物理步间隔中，11 个超过 100 ms，其余非相机间隔无一次超限。`poll_detection` p99 / max 为 168.527 / 314.832 ms。7 段发送看门狗超时的首次触发均发生在检测调用期间。66 次超时发送中有 61 次位于检测调用期间。
- C 组 S1 的 `poll_detection` p99 / max 为 241.527 / 406.140 ms。35 段发送超时中有 30 段在检测调用期间开始。上述 B、C 两例的发送失败计数均为 0。控制侧计算、视觉耗时与仿真侧 LowState 间隔需要分别记录。
- 建议在相机发布、检测、命令更新和发送处使用同一单调时钟，分开报告逐段耗时、数据年龄、看门狗触发及写失败。优先验证仿真渲染与主控视觉的异步处理，保留现有安全超时阈值。

### 5.3 S2 标定和 S3 持箱暂停

| S2 运行 | `c` 恢复的 roll / pitch (°) | 复核残差 (° / mm) | 对照交接期望 < 0.2° |
| :--- | ---: | ---: | :---: |
| B · STL，424×240 | 0.9571 / 5.9953 | 0.2351 / 8.31 | 未达到 |
| C · 内置，424×240 | 1.2647 / 4.9493 | 0.1945 / 4.64 | 达到 |
| D · 内置，212×120 | 1.1649 / 4.8803 | 0.1768 / 3.20 | 达到 |

三次都注入 (+1.30°, +5.52°, 0°)。[配置](../sim2real/configs/g1edu_u2_v6_v35b.yaml#L73)允许倾角 < 1.0° 且绝对高度误差 < 15 mm，因此三次均进入搜索。[当前实现](../scripts/sim2real/deploy_g1_onboard.py#L991)同一帧用 `[READY]` 覆盖 `Calibrated` 提示，写入的 `num_inliers=0` 是固定参数。以上数据读取自每轮单独归档的 YAML，建议同步文档与程序门槛并记录真实内点数。

D 组 S3 中，`run.npz` 的零基索引 1467～1616 共 150 帧为 `PAUSED_STAND`，索引 1617 恢复搬运。LowState 时间差 3.024 s，墙钟 3.032 s。期间箱心高度 0.6000～0.6486 m，`holding_box=True`，`contact_intent=1.0`，没有掉箱。按 `tracker_meta.json` 的 `pol_to_sdk` 映射，SDK 15～28 的高层手臂参考最大峰峰值仅 `1.19e-7 rad`。同期 Tracker 输出 `q_cmd_sdk` 的臂关节最大峰峰值为 0.44181 rad，实测关节为 0.29330 rad。暂停锁住了高层参考，关节仍有闭环调整。恢复后未完成稳定放箱。

### 5.4 放箱附近出现重新定位与目标跳变

D 组 S2 曾两次丢失箱体，三次进入搬运。最终位置误差 11.62 cm、朝向误差 1.10°，但未满足放箱锁定。D 组 S3 恢复后曾短暂接近目标，随后重新定位，最终触发 `roll_exceeded(52.1deg)`。下表按控制器与仿真单调时钟对齐，索引从 0 开始。

| 例 / 重设目标帧 | `goal_dist_xy_m` 上帧 → 本帧 | 同时刻仿真 XY 误差 | 箱心 / 骨盆高度 | 持箱 / 曾抬箱 / 已锁定 |
| :--- | ---: | ---: | ---: | :---: |
| S2 / 1619 | 18.72 → 88.42 cm | 14.37 cm | 0.141 / 0.437 m | 否 / 是 / 否 |
| S3 / 1863 | 12.89 → 91.93 cm | 6.11 cm | 0.145 / 0.439 m | 否 / 是 / 否 |

```text
44.512 s  [VirtualG1] t=31.0s ... box_z=0.141m ... tgt_err=1.4cm c2=10.9deg
45.005 s  [CARRY_ACTIVE] Re-anchored relocated box & target (shift > 0.15m).
```

[主控的挪箱逻辑](../scripts/sim2real/deploy_g1_onboard.py#L1100)在 `CARRY_ACTIVE` 且当前未持箱时可重算相对目标，执行早于[放箱锁定判定](../scripts/sim2real/policy_runtime.py#L1007)。后者要求包含骨盆高于 0.65 m 在内的条件连续满足 10 帧。建议把“接近前箱子被挪动”和“本轮已抬起后放回地面”分开测试，记录原目标、更新目标与锁定计数。两次跳变可复核，尚不能单凭它们认定翻倒的唯一原因。

### 5.5 S4 中央桌腿接触与目标位姿冲突

- **动态接触**。D 组首轮确认障碍峰值 5，场景中有 4 个实体杂物，发生 519 个接触子步。独立重复 S4 时确认峰值 3，发生 226 个接触子步，时间为仿真 13.746～14.988 s。复测所有接触均涉及 `clutter_table_leg_c`，其中右脚底 150、骨盆 74、躯干 10 个子步，部位可同帧重叠。箱心仍在初始高度，未完成抓取或送达，不能判定已通过蓝箱区分。
- **视觉目标变化**。S4 复测第 813 帧（零基）记录到目标 XY 从 (1.846, 0.120) 跳到 (1.737, 0.599) m，仿真中真箱距目标仍为 90.0 cm。建议记录视觉候选与目标 ID，核查在立柱附近的重获取。
- **终点几何**。[`rot90` 预设](../scripts/sim2real/virtual_g1_sim_bridge.py#L64)目标箱心 (1.85, 0.20, 0.14) m，偏航 0°。[蓝色实心箱](../scripts/sim2sim/scene_builder.py#L1151)位于 (1.88, 0.42, 0.14) m，偏航 −30°，两者半尺寸均为 (0.17, 0.15, 0.14) m。在两种几何中分别将真箱置于目标，`mj_forward` 对 0° 和 C2 等价 180° 都生成两个接触点，`mj_geomDistance = −0.144904 m`，与平面分离轴计算一致。向 −Y 平移 14 cm 仍穿透 4.9 mm，平移 15 cm 时净距约 5.1 mm。精确目标存在几何冲突，不能由此推断整个容差范围无解。建议调整蓝箱或目标位置，并在建场时检查目标净空。此问题与途中碰撞中央桌腿分别处理。

下一轮先验证原版双向 DDS 首包与部署包独立启动，再验证相机和控制周期、放箱锁定与 S4 目标净空。PC2 的 FP16 性能及实机项目另行实测。

---

## 6. Round 2 针对性修复与本地复测基线（主开发机回传）

> **修复基准**：基于远程 Round 1 报告 [`73ade26`](https://github.com/yzm671/sugar-fusion/commit/73ade26)，主开发机已对报告第 1.1 / 2.2 / 5.1 ~ 5.5 节全部问题，以及排查中额外定位的 3 项真机隐性根因（`SafetyGuard` 虚拟 PD 力矩截断、模拟相机未屏蔽 `target_vis` 虚拟框、10 Hz LIO 旋转阶跃与同步 A\* 阻塞）完成源码修复并通过全套回归测试。物理 G1 PC2 (`R1~R6`, `B1~B3`) 与 Jetson Orin NX `trtexec` FP16 仍保持 `PENDING_REAL`。

### 6.1 Round 1 根因定位与修复清单

| 来源章节 | 根因 | 修复内容 | 涉及文件 |
| :--- | :--- | :--- | :--- |
| **5.1.1 原版 DDS 0/5** | `unitree_sdk2py 1.0.1` 的 `Channel.SetReader()` 返回 `None`（实例写在 `ch._reader`）；且 `ChannelFactoryInitialize(1, "lo")` 会覆盖 `CYCLONEDDS_URI` 强制启用组播 | 新增 `configure_cyclonedds_loopback_if_needed("lo")`（自动注入 `<AllowMulticast>false</AllowMulticast>` + `Peer 127.0.0.1` 并单参调用 `ChannelFactoryInitialize(domain_id)`）、`resolve_sdk_channel_reader()`（兼容 `SetReader -> None` 回退 `ch._reader`）、`drain_sdk_channel_latest()`（过滤 `InvalidSample`） | `scripts/sim2real/deploy_g1_onboard.py`<br>`scripts/sim2real/virtual_g1_sim_bridge.py` |
| **1.1 & 5.1.2 独立部署包与干净克隆** | `policy_runtime` 引用 `scripts.sim2sim.obstacle_planner` 触发 `sim2sim/__init__.py -> scene_builder -> torch`；干净仓库缺 `box_spec.json` | 拆出零 PyTorch 纯 NumPy 的 `scripts/sim2real/obstacle_planner.py`；`scripts/sim2sim/__init__.py` 改为 PEP 562 按需懒加载；部署包彻底移除 `scripts/sim2sim`；仓库内置 `sim2real/assets/CarryBoxUnified/box_spec.json` (`parametric_box`, `0.34×0.30×0.28 m, 0.75 kg`)；`TC-09` 新增源树外解压 + 空 `PYTHONPATH` + 禁用 `torch/mujoco/sugar_rl` 子进程实测 | `scripts/sim2real/obstacle_planner.py`<br>`scripts/sim2real/policy_runtime.py`<br>`scripts/sim2real/build_g1_runner_bundle.py`<br>`scripts/sim2sim/__init__.py`<br>`scripts/sim2sim/scene_builder.py`<br>`sim2real/assets/CarryBoxUnified/box_spec.json` |
| **5.2 同步视觉与渲染阻塞 + 全链路计时** | 50 Hz 主循环内同步 `poll_detection`（168~406 ms）触发 120 ms TX 看门狗；仿真 500 Hz 线程同步 `llvmpipe` 渲染导致 `LowState > 100 ms`；`run.npz` 未细分耗时 | 主控视觉改为后台异步线程（携带采集时刻 `T_W_torso_vision`）；仿真相机改为独立 `multiprocessing` 子进程（零 GIL 争用）；统一 `time.perf_counter()` 记录 `compute_ms`、`loop_total_ms`、`vision_ms`、`lowstate_age_ms`、`tx_watchdog_trips`、`tx_write_failures`；`FastLioUdpReceiver` 融合 50 Hz IMU 姿态 + 10 Hz LIO 消除转弯阶跃；A\* 同步到 Generator 规划周期并加 `max_expansions=3200` 上限 | `scripts/sim2real/deploy_g1_onboard.py`<br>`scripts/sim2real/virtual_g1_sim_bridge.py`<br>`scripts/sim2real/policy_runtime.py`<br>`scripts/sim2real/obstacle_planner.py`<br>`scripts/sim2real/analyze_run_npz.py` |
| **本地新增根因：`SafetyGuard` 虚拟 PD 力矩截断** | `SafetyGuard` 将 RL Tracker 输出的**虚拟 PD 设定点 `q_target`** 硬截断在物理限位内，导致窄行程关节（`waist_pitch ±0.52 rad`、`ankle_roll ±0.26 rad`）丢失 60%~85% 额定抬箱/侧向平衡力矩，引起半蹲僵死与侧翻 | 新增 `virtual_pd_headroom_rad: 1.60` + `max_q_target_step_rad: 0.60`，在保留硬故障保护与防飞车的同时释放完整额定电机力矩 | `scripts/sim2real/safety_guard.py`<br>`sim2real/configs/g1edu_u2_v6_v35b.yaml` |
| **5.3 标定 `num_inliers` 与提示覆盖** | `num_inliers=0` 写死；同帧 `[READY]` 覆盖 `Calibrated` 提示；文档 `<0.2°` 与配置 `<1.0°` 不一致 | 写入真实 RANSAC 内点数；同帧保留 `Calibrated ... [READY] ...` 双提示；同步文档与配置门槛（`<1.0°` / `<15 mm`） | `scripts/sim2real/deploy_g1_onboard.py`<br>`docs/SIM2SIM_AND_DEPLOY_HANDOFF.md` |
| **5.4 放箱后误重锚与近箱盲区误退出** | 未抬起前的“挪箱重锚”未检查 `not has_lifted_box`，导致终点放箱后目标向前跳变 +0.90 m；接近弯腰盲区触发 `reacquire_loss_frames=6` 回退 `SEARCH_AND_STAND` | 严格用 `(not holding_now) and (not has_lifted_box)` 及近箱区 (`dist < 0.72 m` 或 `pelvis_z < 0.68 m`) 屏蔽重锚与盲区掉帧回退；`reacquire_loss_frames` 调至 12、`box_settle_pos_tol_m` 调至 0.06 m | `scripts/sim2real/deploy_g1_onboard.py`<br>`sim2real/configs/g1edu_u2_v6_v35b.yaml` |
| **5.5 S4 目标净空冲突、虚拟框误检与立柱遮挡** | `rot90` 目标 `(1.85, 0.20)` 与蓝箱 `(1.88, 0.42)` 穿透 14.5 cm；虚拟相机未隐藏 `group=2` 绿色 `target_vis` 幽灵箱；行走倾角延迟将远地面抬成伪障碍；立柱居中劈箱导致 11 cm 偏置与中途切面 | 新增无冲突 `rot90_clutter`（箱 `(1.30, 0.45)`、目标 `(2.30, -0.15)`、`--move_xy 1.00 -0.60`，与蓝箱净距 16 cm）；渲染器隐藏 `geomgroup[2]` 幽灵框；障碍物提取加入距离自适应地面裕度 + 峰高 `>= 13.5 cm` + 3 帧确认；立柱阴影桥接阈值调至 `< 0.26 m`、切面滞后 `-0.85` | `scripts/sim2real/virtual_g1_sim_bridge.py`<br>`scripts/sim2real/depth_box_perception.py`<br>`scripts/sim2real/deploy_g1_onboard.py`<br>`scripts/sim2real/policy_runtime.py` |
| **2.2 全零 `rot6d` NaN 保护** | 全零 6D 旋转输入 ONNX `obs_encoder` 产生 NaN | `OnnxGeneratorBackend.predict()` 新增 `_sanitize_rot6d_np` 退化保护 | `scripts/sim2real/policy_runtime.py` |

### 6.2 主开发机（Windows）Round 2 本地实测结果（6/6 测试套件 + 双进程完整闭环全通）

- **离线与回归套件（6/6 全部 `exit 0`）**：
  - `tests/test_sim2real_deployment.py` (`TC-01 ~ TC-12`, 9/9 methods)：**PASS**（`TC-08` `latched=True, min_pz=0.429m, max_oz=0.727m, final_err=13.5cm`；`TC-09` 独立解压包零 PyTorch 子进程 PASS + `loop_p99=8.69ms`；`TC-10` `res_tilt=0.002°`；`TC-11` 双进程 `fsm_p99=6.99ms, loop_p99=10.08ms, ls_age_max=17.6ms, wd=0`；`TC-12` 全部 Round 1 回归 PASS）
  - `scripts/sim2real/orin_check.py --mode all --ddim_steps 4`：**PASS**（`Py3.8 AST: 14/14 ok`, `tracker p99=2.001ms`, `generator max=20.07ms`, `astar p50=0.987ms`, `loop p99=4.639ms`, 3/3 `opset=16, trt85_safe=True, forbidden=[]`）
  - `scripts/sim2real/build_g1_runner_bundle.py`：**PASS**（`23 files, 53.43 MiB`，零 `scripts/sim2sim` 依赖）
  - `tests/test_gemini335_onboard_perception.py` / `tests/test_v35_omni_upgrade.py` / `tests/test_mujoco_sim2sim.py`：**3/3 ALL PASS**
- **双进程实测（`virtual_g1_sim_bridge.py` ↔ `deploy_g1_onboard.py`, UDP + LIO + SHM, `noise_scale=1.0`, `action_delay_ms=12.0`）**：

| 本地双进程用例 | 状态机序列 | FSM p50/p99 (ms) | Loop p50/p99 (ms) | LowState Age p99/max (ms) | TX WD / Fail | 最低骨盆 / 最高箱心 | 终点误差 / C2 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **S1** `straight` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` | `4.28 / 10.18` | `6.18 / 15.17` | `14.30 / 18.72` | `0 / 0` | `0.426 m / 0.744 m` | `4.6 cm / 5.6°` | 完整放箱并自动站稳，零故障 |
| **S3** `straight` (`0.40 kg`) | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` | `4.05 / 9.56` | `6.14 / 16.36` | `14.70 / 20.43` | `0 / 0` | `0.422 m / 0.761 m` | `9.4 cm / 12.0°` | 轻箱完整搬运放稳，零故障 |
| **S4** `rot90_clutter` (`--move_xy 1.00 -0.60 --enable_avoidance`) | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` | `3.95 / 10.83` | `5.97 / 15.47` | `14.71 / 17.81` | `0 / 0` | `0.427 m / 0.741 m` | `9.2 cm / 10.8°` | 完整搬运并自动 `SAFE_STAND`；全程抱箱搬运/放箱 0 碰撞（初始绕桌腿时有 661 子步轻微擦碰） |

### 6.3 远程 Linux (Ubuntu 22.04 + `unitree_sdk2py` + `cyclonedds`) Round 2 复测填写表

请在远程测试机执行 `git pull origin v2-speed-opt` 后，**不装 PyTorch、不手动生成资产、不加任何外部 DDS 适配脚本**，直接按 [SIM2SIM_AND_DEPLOY_HANDOFF.md](./SIM2SIM_AND_DEPLOY_HANDOFF.md) 复测并回填下表：

| 复测项 | 预期结果 | 远程实测 (`PASS/FAIL`) | 关键数据（状态序列 / FSM p99 / Loop p99 / LowState max / TX WD / 落点误差 / clutter） |
| :--- | :--- | :---: | :--- |
| 干净克隆零 PyTorch 跑 `test_sim2real_deployment.py` (`TC-01 ~ TC-12`) | 9/9 PASS（含 `TC-09` 独立包与 `TC-11` 双进程） | | |
| 独立解压 `fusion-g1-runner-v35b.tar.gz` 源树外执行 `preflight` / `check` / `--help` | 3/3 返回 0（零 `torch/sim2sim` 报错） | | |
| **S1** 原生 `--transport dds --dds_domain_id 1 --dds_interface lo` | 无需外部适配完成首包 + 完整搬运进 `SAFE_STAND` | | |
| **S2** 原生 DDS + `rot90` + `(+1.30°, +5.52°)` 倾角 + 按 `c` 标定 | 写入真实 `num_inliers > 0` + 保留双提示 + 90° 搬运进 `SAFE_STAND` | | |
| **S3** 原生 DDS + `0.40 kg` + 按 `p` 锁臂暂停 3 秒并续搬 | 暂停不掉箱 + 恢复后无目标跳变 + 进 `SAFE_STAND` | | |
| **S4** 原生 DDS + `rot90 --clutter` + `--move_xy 1.00 -0.60 --enable_avoidance` | 确认障碍 4~5 + 蓝箱无误抓 + 绕行送达进 `SAFE_STAND` | | |
| **S5** 原生 DDS + `o` 键 / `Ctrl+Z` / `kill -9` 看门狗 | 1 帧阻尼 / 超时自动跌回 `kd=8.0` | | |
| **PC2 实机 (`R1~R6`, `B1~B3`) & Orin NX `trtexec` FP16** | 上机前单独验证 | `PENDING_REAL` | 未连接物理 G1 / Orin NX |

