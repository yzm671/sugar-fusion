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

**2026-12-26 复测结论**　拉取并核对 [`223d24704034`](https://github.com/yzm671/sugar-fusion/commit/223d247040344ca77685f32b6d3912e0adefe9a7) 后，独立部署包 **3/3 通过**，无 PyTorch 的完整测试套件仍失败，**原生 DDS 首帧同步 0/5**。五例均在启动时双向等待，未产生 `run.npz` 或仿真真值。下方 UDP 记录只用于定位后续环节，不计入 DDS 验收。建议先解决首包阻塞和恢复时的阻尼保持问题，暂缓上机。

| 复测项 | 预期结果 | 远程实测 (`PASS/FAIL`) | 关键数据（状态序列 / FSM p99 / Loop p99 / LowState max / TX WD / 落点误差 / clutter） |
| :--- | :--- | :---: | :--- |
| 干净克隆零 PyTorch 跑 `test_sim2real_deployment.py` (`TC-01 ~ TC-12`) | 9/9 PASS（含 `TC-09` 独立包与 `TC-11` 双进程） | **FAIL** | 无 `torch` 两次分别通过 6/9、7/9 个方法。TC-08 与 TC-11 均因仿真侧导入 `torch` 失败。TC-09 首次时延超预算，重跑通过。 |
| `orin_check.py --mode all --ddim_steps 4`（无 PyTorch） | AST、三个 ONNX 模型与离线时延检查通过 | **PASS** | 两次均通过。AST 14/14，3/3 为 opset 16 且 `trt85_safe=True`。Loop p99 为 7.835 / 6.724 ms。 |
| 独立解压 `fusion-g1-runner-v35b.tar.gz` 源树外执行 `preflight` / `check` / `--help` | 3/3 返回 0（零 `torch/sim2sim` 报错） | **PASS** | 23 个文件，包内校验 22/22。三个命令退出码均为 0，`check` 的 Loop p99 为 8.509 ms。 |
| **S1** 原生 `--transport dds --dds_domain_id 1 --dds_interface lo` | 无需外部适配完成首包 + 完整搬运进 `SAFE_STAND` | **FAIL** | `straight` 已启动。主控等不到首帧 `LowState`，未进入 `PRE_HANGING`。去掉窗口并延长至 30 s 仍阻塞。 |
| **S2** 原生 DDS + `rot90` + `(+1.30°, +5.52°)` 倾角 + 按 `c` 标定 | 写入真实 `num_inliers > 0` + 保留双提示 + 90° 搬运进 `SAFE_STAND` | **FAIL** | `rot90` 与倾角注入已生效。首帧阻塞，未到 `GROUND_VERIFY`，无法执行 `c`，没有生成标定文件。 |
| **S3** 原生 DDS + `0.40 kg` + 按 `p` 锁臂暂停 3 秒并续搬 | 暂停不掉箱 + 恢复后无目标跳变 + 进 `SAFE_STAND` | **FAIL** | `--box_mass 0.40` 已传入。首帧阻塞，未持箱，无法执行 `p` 暂停与续搬。 |
| **S4** 原生 DDS + `rot90 --clutter` + `--move_xy 1.00 -0.60 --enable_avoidance` | 确认障碍 4~5 + 蓝箱无误抓 + 绕行送达进 `SAFE_STAND` | **FAIL** | 已选 `rot90_clutter`，主控确认 `avoidance=True`、`move_xy=(1.0, -0.6)`。启动净距约 0.16 m。首帧阻塞，未执行绕行。 |
| **S5** 原生 DDS + `o` 键 / `Ctrl+Z` / `kill -9` 看门狗 | 1 帧阻尼 / 超时自动跌回 `kd=8.0` | **FAIL** | 首帧阻塞，主控未启动 TX。未进入可测试 `o` 或暂停主控的阶段，两种保护均无法在 DDS 下判定。 |
| **PC2 实机 (`R1~R6`, `B1~B3`) & Orin NX `trtexec` FP16** | 上机前单独验证 | `PENDING_REAL` | 未连接物理 G1 / Orin NX |

#### 6.3.1 环境、离线测试与源树外解压

在 WSL2 Ubuntu 22.04.5 x86_64、Python 3.10.12、i5-10210U、CPU ONNX Runtime 1.22.0、MuJoCo 3.5.0、软件渲染下测试。无 torch 环境与既有仿真环境的 `unitree_sdk2py 1.0.1` 与 `cyclonedds 0.10.2` 版本相同，已比对 `channel.py` 与 `sub.py` 的文件哈希。全程未改动受跟踪源码，未加 DDS 适配器，未注入首包，未新装 PyTorch。

移除了上一轮手工生成的 `data/CarryBoxUnified/`。本轮从拉取后的提交另建干净克隆，无 `data/CarryBoxUnified/`、`data/OmniCarryBox/` 或外置 G1 STL。仿真走[内置箱体规格](../sim2real/assets/CarryBoxUnified/box_spec.json)与 CAD 惯量简化几何，默认箱体为 `0.34 × 0.30 × 0.28 m`、`0.75 kg`，仅 S3 覆盖为 `0.40 kg`。每例启动前检查标定文件不存在。

| `python -u tests/test_sim2real_deployment.py` | 首次无 torch | 重跑无 torch | 既有 torch 2.7.0+cpu 环境对照 |
| :--- | :--- | :--- | :--- |
| TC-01～07、TC-10、TC-12（合计 6 个方法） | 6/6 | 6/6 | 6/6，TC-10 倾角残差 0.002° |
| TC-08 闭环 | 导入失败 | 同一错误 | 730 步，`latched=True`，最低骨盆 0.445 m，最高箱心 0.702 m，末端误差 8.1 cm |
| TC-09 离线检查与独立包 | Loop p99 16.724 ms，超过 14 ms | 7.049 ms，通过 | 6.484 ms，通过 |
| TC-11 双进程 UDP | 仿真导入失败，主控等首包超时 | 同一错误 | 324 步，进入 `CARRY_ACTIVE`，规划请求/交付 6/6，TX WD 0，LowState 最大 20.0 ms |
| 测试方法通过数 / 退出码 | **6/9 · 1** | **7/9 · 1** | **9/9 · 0** |

- [TC-08](../tests/test_sim2real_deployment.py#L330) 与[虚拟桥](../scripts/sim2real/virtual_g1_sim_bridge.py#L59)均导入 [`scene_builder.py`](../scripts/sim2sim/scene_builder.py#L34)。`sugar_rl.supermimic.__init__` 加载 [`env_bridge.py`](../source/sugar_rl/sugar_rl/supermimic/env_bridge.py#L23) 时触发 `ModuleNotFoundError: No module named 'torch'`。[`urdf_kinematics.py`](../source/sugar_rl/sugar_rl/supermimic/urdf_kinematics.py#L23) 本身也直接导入 `torch`。无 torch 单独启动原生 DDS 仿真同样在建场前退出。后续双进程测试仅仿真端复用既有含 torch 环境，主控、离线检查、打包和分析继续使用无 torch 环境。
- 对照组 TC-11 的 FSM / 整环 p99 为 **18.11 / 24.12 ms**，超过 14 / 20 ms 预算。[该测试的断言](../tests/test_sim2real_deployment.py#L655)未检查两项时延或要求进入 `SAFE_STAND`。
- 独立执行 `python -u scripts/sim2real/build_g1_runner_bundle.py` 生成 53.43 MiB 的归档，`REVISION.txt` 中 `git_head=223d24704034`。SHA-256 为 `6f64f67cf0f183e1f95d0f2c227fa008e1711b299969f906c3984889c1b5b11e`。解压至源树外的同级目录，清空 `PYTHONPATH`，确认源树不在 `sys.path`，`torch`、`sugar_rl`、`scripts.sim2sim` 均不可见。依次执行 `bash run_real.sh preflight`（AST 13/13）、`bash run_real.sh check --ddim_steps 4` 和 `python -u scripts/sim2real/deploy_g1_onboard.py --help`，均返回 0。

下表为 `orin_check` 在 x86 CPU 上的离线结果，单位 ms。三次审计的 tracker、obs_encoder、denoiser 均为 `opset=16`、`trt85_safe=True`、`forbidden=[]`。Python 3.8 只做 AST 兼容性检查。未在 Orin NX 上构建或运行 TensorRT FP16 引擎。

| 离线检查（DDIM 4） | Tracker p50 / p99 | Generator p50 / max | A* p50 | Loop p50 / p99 |
| :--- | ---: | ---: | ---: | ---: |
| 源树首次 | 1.227 / 2.127 | 16.77 / 17.21 | 1.439 | 3.765 / 7.835 |
| 源树重跑 | 1.934 / 4.891 | 31.26 / 37.16 | 1.467 | 3.325 / 6.724 |
| 独立包 check | 1.217 / 2.249 | 16.77 / 18.77 | 1.522 | 3.812 / 8.509 |

<details>
<summary>展开首次无 torch 的 orin_check 原始输出（末尾是工具打印的命令提示）</summary>

```text
[PREFLIGHT] Py3.8 AST: checked=14 ok=True
[ORIN_CHECK] Metrics: {"ddim_steps": 4, "tracker_p50_ms": 1.227, "tracker_p99_ms": 2.127, "generator_p50_ms": 16.77, "generator_max_ms": 17.21, "astar_p50_ms": 1.439, "loop_compute_p50_ms": 3.765, "loop_compute_p99_ms": 7.835}
  ONNX tracker                | opset=16 | trt85_safe=True | forbidden=[]
  ONNX generator_obs_encoder  | opset=16 | trt85_safe=True | forbidden=[]
  ONNX generator_denoiser     | opset=16 | trt85_safe=True | forbidden=[]
[ORIN_CHECK] OFFLINE CHECK PASSED!
  PC2 TensorRT 8.5.2 FP16 build commands:
    trtexec --onnx=sim2real/models/v35b_onnx/generator_obs_encoder.onnx --saveEngine=sim2real/models/v35b_trt_fp16/obs_encoder_fp16.engine --fp16
    trtexec --onnx=sim2real/models/v35b_onnx/generator_denoiser.onnx --saveEngine=sim2real/models/v35b_trt_fp16/denoiser_fp16.engine --fp16
```

</details>

#### 6.3.2 原生 DDS 首包阻塞

按 S1 → S5 逐例重启虚拟桥和主控。虚拟桥使用 `--transport dds --viewer`，主控使用 `--lowlevel_transport dds --camera_source shm`，两侧均为 `--dds_domain_id 1 --dds_interface lo`。每次仅开放隔离网络空间的 `lo`，启动前不预设 `CYCLONEDDS_URI`。保留 424 × 240 相机、`noise_scale=1.0`、`action_delay_ms=12.0`。除 S4 外，主控使用 `--move_xy 0.90 0.0`。S4 为 `--preset rot90 --clutter` 配合 `--move_xy 1.00 -0.60 --enable_avoidance`。

以主控打印 `Waiting for first valid LowState frame...` 为起点，五次分别等待 **12.008 / 12.002 / 12.009 / 12.001 / 12.007 s** 后采集线程栈，再终止本次仿真进程。12 s 为外部观察窗口。五次均未出现 `LowState synced!`，双方共 10 条主线程栈都停在 `dds_waitset_wait_impl`。SIGINT 未使阻塞的读取返回，随后用 SIGTERM 结束。未进入记录环节，状态序列、耗时、TX 计数、落点误差和接触子步均为 **N/A**，无 DDS 输入可供 `analyze_run_npz.py` 分析。

**S1 复核**　去掉 `--viewer` 后等到 30.007 s 仍无首帧。仅在该隔离回环的 7650～7700 端口被动采集到 170 个 RTPS 报文，含 `rt/lowstate` 与 `rt/lowcmd` 主题声明。主题声明不能证明业务样本送达。另一次无窗口复核以只读方式采集两个 Python 主线程，均走到下列等待路径。

```text
virtual_g1_sim_bridge.main → poll_lowcmd
deploy_g1_onboard.main     → read_lowstate
  ↳ drain_sdk_channel_latest → Channel.Read(0) → __Reader.Read
    → take_one → take_iter → WaitSet.wait → dds_waitset_wait_impl
```

1. [仓库的 reader 解析](../scripts/sim2real/deploy_g1_onboard.py#L551)检查 `SetReader` 返回值和 `channel._reader`。实测所用的 [Unitree SDK](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/core/channel.py) 1.0.1 中，`SetReader` 没有返回值，实际 `DataReader` 在 `channel._Channel__reader._Reader__reader`。两侧均落到[第 576 行](../scripts/sim2real/deploy_g1_onboard.py#L576)的 `channel.Read(0)`。[TC-12 的替身](../tests/test_sim2real_deployment.py#L678)把 `_reader` 直接设为带 `take` 的对象，未覆盖本机 SDK 的结构。
2. SDK 将 0 秒传给 `take_one`。实测所用的 [CycloneDDS Python](https://github.com/eclipse-cyclonedds/cyclonedds-python/blob/master/cyclonedds/sub.py) 0.10.2 的 `sub.py:294` 执行 `timeout = timeout or duration(weeks=99999)`。零超时变成长等待，空队列时在第 302 行等待。
3. [虚拟桥](../scripts/sim2real/virtual_g1_sim_bridge.py#L636)先读 `LowCmd`，到[第 688 行](../scripts/sim2real/virtual_g1_sim_bridge.py#L688)才发 `LowState`。[主控](../scripts/sim2real/deploy_g1_onboard.py#L1729)先等有效 `LowState` 才启动 TX。两边互等，主控也无法执行本次读取之后的超时检查。

建议先对真实 SDK 增加两项回归，验证空队列读取能及时返回，以及没有任何 `LowCmd` 时虚拟桥也会先发布 `LowState`。再验证主控收到首帧后才启动 TX。保留独立的启动超时检查，避免首包失败时没有诊断记录。

#### 6.3.3 仓库自带 UDP 对照（单列，不计入 DDS 通过数）

将低层传输改为 `--transport udp` / `--lowlevel_transport udp`，保持 LIO、SHM、场景、噪声、延迟与控制参数不变。先带窗口跑一轮，再去掉 `--viewer` 复核。S5 将按键和暂停进程分开跑。下表是 12 份 `run.npz` 搭配各自 `--sim_truth` 的结果。末帧 XY / C2 取自仿真停止时的真值，包含故障后的运动。时延单位为 ms，障碍数为确认峰值，接触计数为仿真子步。

**两轮 S1～S4 均未进入 `SAFE_STAND`。** 八次搬运中只有无窗口 S3 的 FSM 与整环 p99 同时低于 14 / 20 ms，仍有单帧超过 20 ms。两轮均无 TX 写入失败。主控的 LowState age 从最近一次本地成功读取计时，和仿真发布间隔 `max_ls_dt` 分开解读。

| UDP 对照 | 步数 | FSM / Loop p99 | LowState 最大 | TX WD / 写失败 | 箱心最高 m | 末帧 XY cm / C2 ° | 障碍 / 接触 | 退出原因 |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :--- |
| 带窗口 S1 | 1112 | 28.39 / 37.64 | 20.97 | 0 / 0 | 0.745 | 40.94 / 57.71 | 0 / 0 | `roll_exceeded(-45.4deg)` |
| 带窗口 S2 | 1663 | 22.38 / 32.37 | 1.15 | 11 / 0 | 0.209 | 44.24 / 71.55 | 0 / 0 | `roll_exceeded(-48.4deg)` |
| 带窗口 S3 | 650 | 32.52 / 40.01 | 21.39 | 0 / 0 | 0.214 | 68.09 / 18.49 | 0 / 0 | `roll_exceeded(46.5deg)` |
| 带窗口 S4 | 1074 | 32.16 / 44.04 | 1.27 | 0 / 0 | 0.140 | 116.62 / 90.00 | 6 / 1650 | `pitch_exceeded(-36.4deg)` |
| 带窗口 S5 按键（未及按键） | 1889 | 27.56 / 40.87 | 1.78 | 0 / 0 | 0.140 | 90.00 / 0.00 | 0 / 0 | `pitch_exceeded(-40.6deg)` |
| 带窗口 S5 暂停 | 360 | 22.18 / 31.35 | 1.36 | 2 / 0 | 0.141 | 87.02 / 1.91 | 0 / 0 | `roll_exceeded(80.9deg)` |
| 无窗口 S1 | 378 | 19.25 / 25.86 | 1.23 | 0 / 0 | 0.146 | 76.93 / 22.51 | 0 / 0 | `roll_exceeded(46.5deg)` |
| 无窗口 S2 | 2905 | 20.27 / 28.39 | 13.68 | 0 / 0 | 0.749 | 111.45 / 43.44 | 0 / 0 | `roll_exceeded(-45.6deg)` |
| 无窗口 S3 | 1941 | 13.01 / 18.55 | 16.87 | 0 / 0 | 0.715 | 20.98 / 25.14 | 0 / 0 | `pitch_exceeded(-36.6deg)` |
| 无窗口 S4 | 715 | 25.22 / 33.34 | 0.91 | 0 / 0 | 0.140 | 116.62 / 90.00 | 4 / 954 | `pitch_exceeded(-37.6deg)` |
| 无窗口 S5 按键 | 251 | 10.46 / 15.25 | 0.97 | 0 / 0 | 0.140 | 90.00 / 0.00 | 0 / 0 | `operator_o_key` |
| 无窗口 S5 暂停 | 248 | 15.97 / 22.44 | 0.77 | 0 / 0 | 0.141 | 80.90 / 3.26 | 0 / 0 | `roll_exceeded(-61.7deg)` |

**S1 直行**　带窗口时抬箱至 0.745 m 后侧翻，无窗口时最高 0.146 m。两次均未完成稳定放箱。

**S2 标定**　两次 `c` 标定均写入真实内点数，同一行保留 `Calibrated` 和 `[READY]`，随后进入搜索。带窗口与无窗口的内点数分别为 4934 / 3828，残余倾角为 0.2795° / 0.1231°，高度误差为 14.28 / 5.80 mm，均满足 < 1° 和 < 15 mm。每次 S2 后立即删除 `sim2real/configs/gemini335_calib.yaml`，S3 前再次检查不存在。**带窗口 S2 记录 11 次 TX 看门狗触发**。从零计数的第 171 帧恰为标定结束、切入 `SEARCH_AND_STAND` 的帧，FSM / 整环耗时 212.70 / 226.18 ms，是该次唯一超过 120 ms 的循环。无窗口对应帧为 70.84 / 72.98 ms，WD 0。日志只保存 WD 总数，无法逐次归因。

**S3 暂停与续搬**　带窗口时未到持箱暂停点即翻倒。无窗口时第 553～704 帧为 `PAUSED_STAND`，共 152 帧，第 705 帧恢复 `CARRY_ACTIVE`。两次 `p` 相隔 3.031 s，LowState 时间差 3.040 s。暂停和恢复提示均为 `holding_box=True`，期间 `contact_intent` 最低为 1.0，三次整秒采样的箱心高度为 0.683、0.679、0.681 m，未见掉箱。SDK 15～28 的手臂指令与关节实测最大峰峰值为 0.570 / 0.461 rad，日志未记录高层锁臂参考，无法证明该参考逐帧不变。恢复前后 `goal_dist_xy_m` 从 40.65 变到 40.54 cm，此后最大单帧变化为 9.61 cm，未见重锚提示或上一轮约 0.9 m 的跳变。最小目标距离 5.26 cm，最终仍因俯仰超限退出。

**S4 障碍与净空**　两次均使用箱心 (1.30, 0.45) m、目标 (2.30, −0.15) m。`target_min_clutter_gap_m=0.162`，原先的目标穿透已消除。确认障碍峰值为 6 / 4，接触为 1650 / 954 个子步。两次箱心最高均为 0.140 m，末帧 XY 距目标 116.62 cm。没有完成抓取，无法验证蓝箱区分或持箱避障。接触子步不代表独立碰撞次数。

**S5 按键**　带窗口时在搜索阶段已触发俯仰保护。无窗口时按 `o`，零基第 249 帧为 `CARRY_ACTIVE`，第 250 帧为 `DAMPING_HOLD`，原因为 `operator_o_key`。从写入按键前的时间戳到回环首个 29 关节全部 `kp=0, kd=8` 的命令约 11.7 ms。其间 +1.8 ms 仍有一个常规 TX 包，随后捕获的 36 个阻尼包均保持该增益。观察到一个 50 Hz 控制周期内切换，不能据此承诺按键后的首个 100 Hz 包必为阻尼。

**S5 主控暂停与恢复**　另起会话在 `CARRY_ACTIVE` 暂停本地模拟主控约 1.2 s（`SIGSTOP / SIGCONT`）。带窗口 / 无窗口的发包间隙为 1215 / 1216 ms，暂停期间均无命令，仿真端分别采到 `cmd_age=1026 / 323 ms`。进程暂停时 TX 线程也停止，WD 总数 2 / 0 无法单独证明 [120 ms 主控看门狗](../scripts/sim2real/deploy_g1_onboard.py#L824)在暂停期间运行。

- **断流保护**　额外一例仅用标准 Python 调试器读取 [UDP 虚拟桥的超时分支](../scripts/sim2real/virtual_g1_sim_bridge.py#L645)。在指令年龄 352.76 ms、吊架已释放、动作延迟 6 个子步时，29 维 `kp_cmd / kd_cmd` 和 MuJoCo 执行器的实际增益均为 `0 / 8`。确认当时已处于阻尼，未测定首次切换时刻。该例有调试开销，单列于末尾。
- **恢复风险**　按[仓库定义的 UDP 格式](../scripts/sim2real/deploy_g1_onboard.py#L520)离线核对两次正常运行的命令序号。带窗口时恢复后先发 2 个阻尼包，随后 3 个包出现非零 `kp`。无窗口时恢复后的前 4 个包即为非零 `kp`。两次最大 `kp` 均为 99.10，随后重新进入阻尼并记录滚转超限。建议补测恢复后是否应锁存阻尼，直到收到新的有效状态并显式重新使能。此观察仅适用于本机 UDP 仿真。

#### 6.3.4 `analyze_run_npz.py` 输出（仅 UDP 对照）

以下各表由 `python -u scripts/sim2real/analyze_run_npz.py <run.npz> --sim_truth <真值.json>` 逐例生成。表中 `Budget / Target` 是分析器给出的通用目标，实测状态看 `Value` 列。S5 的按键阻尼与故障保护按各自目的判断。

<details>
<summary>带窗口 · S1 · roll_exceeded(-45.4deg)</summary>

`session_20261226-221341/run.npz` · `s1_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `1112` steps (`23.50 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(-45.4deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `10.63 / 28.39 / 48.67 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `15.26 / 37.64 / 58.62 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `60.90 / 487.16 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 20.97 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `27 / 27` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `7.09 rad/s` / `1.723 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.240 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `1.2 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.415m (all=0.151m)`, `max_obj_z=0.745m`, `final_err=40.9cm`, `c2_err=57.7deg`, `clutter_contacts=0`, `max_ls_dt=26.8ms`

</details>

<details>
<summary>无窗口 · S1 · roll_exceeded(46.5deg)</summary>

`session_20261226-221907/run.npz` · `s1_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `378` steps (`7.62 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(46.5deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `6.42 / 19.25 / 31.65 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `8.36 / 25.86 / 36.82 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `22.30 / 119.59 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 1.23 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `7 / 7` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `3.66 rad/s` / `1.405 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.168 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `88.1 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.435m (all=0.147m)`, `max_obj_z=0.146m`, `final_err=76.9cm`, `c2_err=22.5deg`, `clutter_contacts=0`, `max_ls_dt=22.0ms`

</details>

<details>
<summary>带窗口 · S2 · roll_exceeded(-48.4deg)</summary>

`session_20261226-221422/run.npz` · `s2_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `1663` steps (`34.57 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(-48.4deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `11.43 / 22.38 / 212.70 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `16.96 / 32.37 / 226.18 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `66.43 / 165.75 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 1.15 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `11 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `8 / 8` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `5.79 rad/s` / `1.479 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.187 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `53.5 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.427m (all=0.234m)`, `max_obj_z=0.209m`, `final_err=44.2cm`, `c2_err=71.5deg`, `clutter_contacts=0`, `max_ls_dt=22.4ms`

</details>

<details>
<summary>无窗口 · S2 · roll_exceeded(-45.6deg)</summary>

`session_20261226-222010/run.npz` · `s2_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `2905` steps (`58.87 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(-45.6deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `7.56 / 20.27 / 70.84 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `10.79 / 28.39 / 72.98 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `21.69 / 274.28 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 13.68 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `111 / 110` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `10.79 rad/s` / `1.791 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.185 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `1.1 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.117m (all=0.095m)`, `max_obj_z=0.749m`, `final_err=111.5cm`, `c2_err=43.4deg`, `clutter_contacts=0`, `max_ls_dt=21.4ms`

</details>

<details>
<summary>带窗口 · S3 · roll_exceeded(46.5deg)</summary>

`session_20261226-221443/run.npz` · `s3_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `650` steps (`13.86 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(46.5deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `11.33 / 32.52 / 37.03 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `17.20 / 40.01 / 51.83 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `78.41 / 239.53 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 21.39 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `7 / 7` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `6.99 rad/s` / `1.456 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.177 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `61.8 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.376m (all=0.212m)`, `max_obj_z=0.214m`, `final_err=68.1cm`, `c2_err=18.5deg`, `clutter_contacts=0`, `max_ls_dt=20.1ms`

</details>

<details>
<summary>无窗口 · S3 · pitch_exceeded(-36.6deg)</summary>

`session_20261226-222053/run.npz` · `s3_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `1941` steps (`38.84 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> PAUSED_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `pitch_exceeded(-36.6deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `7.63 / 13.01 / 25.29 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `10.57 / 18.55 / 29.36 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `22.45 / 290.02 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 16.87 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `67 / 66` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `10.58 rad/s` / `2.200 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.181 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `5.3 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.158m (all=0.113m)`, `max_obj_z=0.715m`, `final_err=21.0cm`, `c2_err=25.1deg`, `clutter_contacts=0`, `max_ls_dt=21.9ms`

</details>

<details>
<summary>带窗口 · S4 · pitch_exceeded(-36.4deg)</summary>

`session_20261226-221513/run.npz` · `s4_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `1074` steps (`23.76 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `pitch_exceeded(-36.4deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `12.50 / 32.16 / 70.78 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `18.91 / 44.04 / 80.92 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `147.25 / 297.31 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 1.27 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `19 / 18` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `6.14 rad/s` / `1.368 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.315 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `114.4 cm` / `0.01` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `6` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.424m (all=0.121m)`, `max_obj_z=0.140m`, `final_err=116.6cm`, `c2_err=90.0deg`, `clutter_contacts=1650`, `max_ls_dt=22.2ms`

</details>

<details>
<summary>无窗口 · S4 · pitch_exceeded(-37.6deg)</summary>

`session_20261226-222112/run.npz` · `s4_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `715` steps (`14.75 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `pitch_exceeded(-37.6deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `9.35 / 25.22 / 34.37 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `14.10 / 33.34 / 52.41 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `47.92 / 214.64 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.91 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `37 / 37` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `8.40 rad/s` / `1.817 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.339 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `96.9 cm` / `0.01` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `4` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.125m (all=0.109m)`, `max_obj_z=0.140m`, `final_err=116.6cm`, `c2_err=90.0deg`, `clutter_contacts=954`, `max_ls_dt=31.2ms`

</details>

<details>
<summary>带窗口 · S5 按键 · pitch_exceeded(-40.6deg)（未及按键）</summary>

`session_20261226-221601/run.npz` · `s5_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `1889` steps (`41.00 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `pitch_exceeded(-40.6deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `12.48 / 27.56 / 55.14 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `18.97 / 40.87 / 82.24 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `104.73 / 265.06 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 1.78 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `0 / 0` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `4.72 rad/s` / `0.930 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.218 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `-1.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.263m (all=0.093m)`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`, `max_ls_dt=24.7ms`

</details>

<details>
<summary>无窗口 · S5 按键 · operator_o_key</summary>

`session_20261226-222121/run.npz` · `s5_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `251` steps (`5.00 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `1.74 / 10.46 / 12.33 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `2.23 / 15.25 / 18.26 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `20.75 / 65.53 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.97 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.62 rad/s` / `0.621 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.069 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.2 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.749m (all=0.609m)`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`, `max_ls_dt=19.8ms`

</details>

<details>
<summary>带窗口 · S5 暂停 · roll_exceeded(80.9deg)</summary>

`session_20261226-221617/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `360` steps (`8.77 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(80.9deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `11.37 / 22.18 / 1222.58 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `17.47 / 31.35 / 1231.07 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `115.28 / 280.20 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 1.36 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `2 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `3.49 rad/s` / `0.686 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.442 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `83.5 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.136m (all=0.136m)`, `max_obj_z=0.141m`, `final_err=87.0cm`, `c2_err=1.9deg`, `clutter_contacts=0`, `max_ls_dt=22.1ms`

</details>

<details>
<summary>无窗口 · S5 暂停 · roll_exceeded(-61.7deg)</summary>

`session_20261226-222132/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `248` steps (`6.15 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(-61.7deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `2.39 / 15.97 / 1214.34 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `2.90 / 22.44 / 1218.70 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `28.31 / 582.60 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.77 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.51 rad/s` / `0.610 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.761 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.335m (all=0.219m)`, `max_obj_z=0.141m`, `final_err=80.9cm`, `c2_err=3.3deg`, `clutter_contacts=0`, `max_ls_dt=19.4ms`

</details>

<details>
<summary>附加调试采样，不纳入时延比较 · S5 暂停 · roll_exceeded(-67.7deg)</summary>

`session_20261226-223946/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `1438` steps (`45.37 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(-67.7deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `16.90 / 58.79 / 1229.68 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `26.77 / 84.37 / 1242.59 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `259.06 / 510.03 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `2 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `1 / 1` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `8.09 rad/s` / `0.975 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.494 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `82.2 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.191m (all=0.191m)`, `max_obj_z=0.140m`, `final_err=88.7cm`, `c2_err=0.7deg`, `clutter_contacts=0`, `max_ls_dt=21.4ms`

</details>

---

## 7. Round 3 针对性修复与本地零 PyTorch / 内置 CAD 复测基线（主开发机回传）

> **修复基准**：基于远程 Round 2 报告 [`87803b8`](https://github.com/yzm671/sugar-fusion/commit/87803b8) 第 6.3 节全部 6 项实测根因（原生 `unitree_sdk2py 1.0.1` + `cyclonedds 0.10.2` 首包死锁、无 PyTorch 仿真建场依赖 `torch`、S5 `SIGSTOP/SIGCONT` 恢复漏发 `kp>0`、S2 按 `c` 同期阻塞 212 ms 触发 TX 看门狗、4 核 CPU + `llvmpipe` GIL 争用、以及本地 `--no_stl` 复现出的内置橡胶手偏位与 `BoxPoseFusionFSM` 遮挡/起身锁存缺陷），主开发机已完成全部源码修复并通过 **严格屏蔽 `torch / sugar_rl / sugar_il` 的 9/9 离线套件** 与 6/6 回归测试。物理 G1 PC2 (`R1~R6`, `B1~B3`) 与 Jetson Orin NX `trtexec` FP16 仍保持 `PENDING_REAL`。

### 7.1 Round 2 根因定位与 Round 3 修复清单

| 来源章节 | 根因 | 修复内容 | 涉及文件 |
| :--- | :--- | :--- | :--- |
| **6.3.2 原生 DDS 0/5 首包死锁** | `unitree_sdk2py 1.0.1` 将真实 `DataReader` 存于 `channel._Channel__reader._Reader__reader`（非 `ch._reader`），回退 `channel.Read(0)` 后被 `cyclonedds 0.10.2` `sub.py:294` 转为 `duration(weeks=99999)` 无限阻塞；且虚拟桥先读 `LowCmd` 再发 `LowState` 导致互等 | `resolve_sdk_channel_reader()` 增加 `_Channel__reader._Reader__reader`、2 层属性扫描与公有 `cyclonedds.sub.DataReader` 兜底；`drain_sdk_channel_latest()` **彻底删除 `Channel.Read(0)`** 仅用非阻塞 `.take(8)`；`virtual_g1_sim_bridge.py` 启动即先发首帧 `LowState` 且每步先发 `LowState` 再轮询 `LowCmd`；`TC-12` 补齐 `v1.0.1` 私有属性回归并断言绝不调用 `Channel.Read` | `scripts/sim2real/deploy_g1_onboard.py`<br>`scripts/sim2real/virtual_g1_sim_bridge.py`<br>`tests/test_sim2real_deployment.py` |
| **6.3.1 无 PyTorch `TC-08` / `TC-11` 与仿真桥失败** | `scripts/sim2sim/scene_builder.py:34` 导入 `sugar_rl.supermimic.urdf_kinematics` 间接拉入 `torch` | 切换为纯 NumPy 的 `scripts.sim2real.kinematics_np`（34/34 行运动学树逐位一致，零 `torch` / `trimesh` 依赖）；新增 `use_stl_robot` 参数与 `virtual_g1_sim_bridge.py --no_stl` | `scripts/sim2sim/scene_builder.py`<br>`scripts/sim2real/virtual_g1_sim_bridge.py` |
| **6.3.3 S5 `SIGSTOP/SIGCONT` 恢复漏发 `kp=99.1`** | 进程挂起恢复后 50 Hz 主循环未检查迭代间隔/看门狗状态，在滚转故障前仍下发 3~4 包非零 `kp` | `UnitreeG1LowLevelBridge` 新增 `_watchdog_latched` 永久阻尼锁存、`latch_damping_fault()` 与 `_tx_io_lock`；主循环在调用 `fsm.step()` 前先判 `bridge.watchdog_latched` 或 `iter_gap_ms > lowcmd_watchdog_timeout_ms`，触发后永久锁死 `kp=0, kd=8.0` 直到显式清除；`TC-12` 补齐回归 | `scripts/sim2real/deploy_g1_onboard.py`<br>`tests/test_sim2real_deployment.py` |
| **6.3.3 S2 按 `c` 键阻塞 212.7 ms 触发 11 次 TX WD** | `c` 键地面 RANSAC 标定在 50 Hz `fsm.step()` 内同步执行并与后台视觉线程争用 `_calib_lock` | `GeminiLiveVisionAdapter` 新增 `request_async_calibration()` / `pop_async_calib_result()`，将 RANSAC 标定完全移入后台视觉线程；`OnboardSessionFSM.step()` 支持 `async_calib_result` 零耗时入库；`TC-12` 补齐异步标定回归 | `scripts/sim2real/deploy_g1_onboard.py`<br>`tests/test_sim2real_deployment.py` |
| **6.3.3 / 6.3.4 4 核 CPU + `llvmpipe` + GIL 争用** | 后台视觉线程紧密轮询抢占 Python GIL、Stage A 仍提取杂物点云、每拍重复 FK、且软件渲染 `llvmpipe` 默认开满多线程 | `depth_box_perception.py` 增加 `extract_obstacles=rt_cfg.enable_avoidance`（Stage A 省 35% 算力）与 float32 AABB 预筛自遮挡臂点（15× 加速）；`deploy_g1_onboard.py` 消除每拍重复 `compute_state()` 并对视觉后台加 32 ms 节流 + 5 ms GIL 让渡；`virtual_g1_sim_bridge.py` 渲染子进程强制 `LP_NUM_THREADS=1` / `OMP_NUM_THREADS=1`、相机推帧节流 20 Hz、`--viewer` 节流 25 Hz | `scripts/sim2real/depth_box_perception.py`<br>`scripts/sim2real/deploy_g1_onboard.py`<br>`scripts/sim2real/virtual_g1_sim_bridge.py` |
| **本地 `--no_stl` 复现定位的 3 项控制/几何缺陷** | (1) 内置 CAD 橡胶手内表面位于 `y=-0.022`（较实机 STL `-0.047` 偏窄 4.2 cm）；(2) 低帧率抬箱遮挡时 `palm_vs_vis > 0.18` 漏进 `BLIND_FK_LOCK`，而放箱起身时 `RELEASE_HOLD` 未校验 `palm_vs_vis` 误锁回 `BLIND_FK_LOCK` 阻止 `SAFE_STAND`；(3) 单帧边缘截断噪帧触发误重锚 | 对齐内置 CAD 橡胶手内表面至实机 STL `y_inner=-0.047`；`pose_fusion_fsm.py` 新增带水平 XY 门禁 (`palm_vs_vis_xy < 0.22 m`) 的 `occluded_lift_clamp` 并为 `RELEASE_HOLD -> BLIND_FK_LOCK` 补齐 `palm_vs_vis < 0.18 m` 门禁；`deploy_g1_onboard.py` 挪箱重锚仅接受完整 `top_rect` 检测；`policy_runtime.py` 远距空手避障弦隙提至 `0.36 m` | `scripts/sim2sim/scene_builder.py`<br>`scripts/sim2real/pose_fusion_fsm.py`<br>`scripts/sim2real/deploy_g1_onboard.py`<br>`scripts/sim2real/policy_runtime.py` |

### 7.2 主开发机（Windows）Round 3 本地实测结果（严格零 PyTorch 9/9 + 6/6 套件全通）

- **严格屏蔽 `torch / sugar_rl / sugar_il`（经 `sitecustomize.py` `sys.meta_path` 注入 `ModuleNotFoundError`）离线与打包套件**：
  - `tests/test_sim2real_deployment.py` (`TC-01 ~ TC-12`, **9/9 methods**)：**ALL PASS (`exit 0`, `23.2 s`)**
    - `TC-08` 零 PyTorch ONNX 500 Hz 闭环：`steps=703, latched=True, min_pz=0.429m, max_oz=0.727m, final_err=13.5cm`
    - `TC-09` 算力与源树外独立解压包：`tracker p99=2.345ms, generator max=16.97ms, loop p99=4.728ms`，独立包零 `torch/mujoco/sugar_rl` 子进程全通
    - `TC-10` 标定恢复：`res_tilt=0.002deg, res_h=-0.0mm`
    - `TC-11` 双进程 UDP+LIO+SHM（双进程均屏蔽 `torch`）：`fsm_p99=4.13ms, loop_p99=7.92ms, ls_age_max=18.0ms, wd=0, req/del=8/7, min_pz_active=0.442m`（较 Round 2 `fsm_p99=6.99ms / loop_p99=10.08ms` 提速 ~40%）
    - `TC-12` 全部 Round 1 & Round 2 回归（含 `unitree_sdk2py 1.0.1` `_Channel__reader._Reader__reader`、禁用 `Channel.Read(0)`、异步 `c` 标定、看门狗/卡顿永久阻尼锁存）：**PASS**
  - `scripts/sim2real/orin_check.py --mode all --ddim_steps 4`（零 PyTorch）：**PASS**（`Py3.8 AST: 14/14 ok`, `tracker p50/p99=0.976/2.126ms`, `generator p50/max=15.79/16.57ms`, `astar p50=1.357ms`, `loop p50/p99=2.172/5.175ms`, 3/3 `opset=16, trt85_safe=True, forbidden=[]`）
  - `scripts/sim2real/build_g1_runner_bundle.py`（零 PyTorch）：**PASS**（`23 files, 53.44 MiB`）
- **常规回归套件**：`tests/test_gemini335_onboard_perception.py` / `tests/test_v35_omni_upgrade.py` / `tests/test_mujoco_sim2sim.py`：**3/3 ALL PASS (`exit 0`)**
- **双进程内置 CAD 无 STL 实测（`--no_stl`, UDP + LIO + SHM, `noise_scale=1.0`, `action_delay_ms=12.0`）**：

| 本地 `--no_stl` 双进程用例 | 状态机与姿态表现 | FSM p50/p99 (ms) | Loop p50/p99 (ms) | LowState Age p99/max (ms) | TX WD / Fail | 踝抖动 | 最低骨盆 / 最高箱心 | 落点 / 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **S1** `--no_stl straight` | 零摔倒，完整抱起搬运放箱并于 `t=31~32s` 起身站稳 (`pz=0.761m`) | `2.16 / 5.86` | `3.76 / 9.77` | `16.66 / 19.54` | `0 / 0` | `0.303°` | `0.436 m / 0.715 m` | `min_gdist=11.4 cm`, `c2=8.9°`（`max_sim_sec=32s` 截停在起身末段） |
| **S3** `--no_stl straight` (`0.40 kg`) | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` | `2.42 / 6.58` | `4.34 / 12.37` | `16.21 / 22.60` | `0 / 0` | `0.299°` | `0.423 m / 0.714 m` | **`tgt_err=4.0 cm`, `c2=6.3°`**，完整进入 `SAFE_STAND` |
| **S4** `--no_stl rot90 --clutter` (`--enable_avoidance`) | 零摔倒，确认 `obs=5`，抱箱 90° 绕行搬运全段 **0 杂物碰撞**，放箱并起身 (`pz=0.749m`) | `2.38 / 7.38` | `4.24 / 11.79` | `15.79 / 22.35` | `0 / 0` | `0.330°` | `0.426 m / 0.718 m` | `min_gdist=5.2 cm`（`t=36s` 放箱真值 `10.8 cm / 3.1°`；随后已补齐 `RELEASE_HOLD` 门禁防止二次重锁） |

### 7.3 远程 Linux (Ubuntu 22.04 + `unitree_sdk2py 1.0.1` + `cyclonedds 0.10.2`) Round 3 复测填写表

请在远程测试机执行 `git pull origin v2-speed-opt` 后，在**严格无 PyTorch 隔离环境、不手动生成资产、不加任何外部 DDS 适配脚本**的条件下复测并回填下表：

**Round 3 结论（2026-12-26 UTC）**　零 PyTorch 离线套件和独立包在接电后连续两轮通过，原生 DDS 35/35 首帧同步。S1～S4 的 20 次运行均未满足 Loop p99 < 20 ms。**S5 有 4/10 次恢复首包带非零 `kp`，零漏包验收失败。** 建议先解决这一问题并复测，再评估上机。下表以接电、默认调度的 A / B 两轮为主，保留初测和分核对照，S5 汇总全部逐包检查。

| 复测项 | 预期结果 | 远程实测 (`PASS/FAIL`) | 关键数据（状态序列 / FSM p99 / Loop p99 / LowState max / TX WD / 落点误差 / clutter） |
| :--- | :--- | :---: | :--- |
| 干净克隆零 PyTorch 跑 `test_sim2real_deployment.py` (`TC-01 ~ TC-12`) | **9/9 PASS**（含无 `torch` 下的 `TC-08`、`TC-09`、`TC-11`、`TC-12`） | **PASS** | 接电 A / B 连续 9/9，无跳过。TC-08 放箱锁定，TC-11 双进程进入搬运，TC-12 通过。早期 TC-09 有性能波动，见 7.3.1。 |
| `orin_check.py --mode all --ddim_steps 4`（无 PyTorch） | AST 14/14、3/3 opset-16 `trt85_safe=True`、Loop p99 `< 14 ms` | **PASS** | 接电两轮 AST 14/14、3/3 ONNX 安全检查通过，Loop p99 为 8.269 / 9.894 ms。 |
| 独立解压 `fusion-g1-runner-v35b.tar.gz` 源树外执行 `preflight` / `check` / `--help` | 3/3 返回 0 | **PASS** | 源树外独立解压，校验 22/22。接电两轮均返回 `0 / 0 / 0`，包内 Loop p99 为 7.349 / 8.878 ms。 |
| **S1** 原生 `--transport dds --dds_domain_id 1 --dds_interface lo`（无窗口 & 可选带窗口） | 无需外部适配即刻收到首帧 `LowState`，完整搬运进入 `SAFE_STAND`，`TX WD=0` | **FAIL** | 接电两轮均同步，WD 0。A 横滚超限，B 俯仰超限。含分核对照 5 次仅 1 次进 `SAFE_STAND`。 |
| **S2** 原生 DDS + `rot90` + `(+1.30°, +5.52°)` 倾角 + 按 `c` 异步标定 | **按 `c` 零卡顿 (`TX WD=0`)**、写入真实 `num_inliers > 0`、保留 `Calibrated + [READY]`、90° 搬运进 `SAFE_STAND` | **PASS（标定与搬运流程） / FAIL（目标朝向）** | 接电两轮分别 3975 / 3984 个内点，标定窗口 Loop 最大 10.99 / 13.86 ms，WD 0。均进 `SAFE_STAND`，锁定附近 C2 误差仍为 32.6° / 68.3°。 |
| **S3** 原生 DDS + `0.40 kg` + 按 `p` 锁臂暂停 3 秒并续搬 | 暂停不掉箱、恢复无目标跳变、完成搬运进 `SAFE_STAND` | **PASS（暂停续搬）** | 接电两轮均持箱暂停约 3 秒，续搬进 `SAFE_STAND`，WD 0。全程 Loop p99 为 24.83 / 41.54 ms，时延超标。 |
| **S4** 原生 DDS + `rot90 --clutter` + `--move_xy 1.00 -0.60 --enable_avoidance` | 确认障碍 4~5、蓝箱无误抓、绕行送达进 `SAFE_STAND` | **FAIL** | 接电 A / B 障碍峰值 9 / 4，杂物接触 513 / 22 子步，WD 0。均未进 `SAFE_STAND`。 |
| **S5** 原生 DDS + `o` 键急停 & `SIGSTOP/SIGCONT`（1.2 s）卡顿恢复 | `o` 键 1 拍进 `kp=0, kd=8.0`；**暂停恢复后永久锁存阻尼，零非零 `kp` 漏包** | **FAIL** | 按 `o` 的 5 次均在下一帧转入阻尼，3 次首个阻尼包晚于 20 ms。暂停恢复 4/10 次首包 `kp_max=99.0984`，含接电 1/5。进入阻尼后未见反跳。 |
| **PC2 实机 (`R1~R6`, `B1~B3`) & Orin NX `trtexec` FP16** | 上机前单独验证 | `PENDING_REAL` | 未连接物理 G1 / Orin NX |

#### 7.3.1 零 PyTorch 套件与独立包

从拉取后的 [`6e225a387e54`](https://github.com/yzm671/sugar-fusion/commit/6e225a387e5492175186a76371fd971108952a47) 另建干净克隆，使用 WSL2 Ubuntu 22.04.5、i5-10210U、Python 3.10.12、NumPy 2.2.6、MuJoCo 3.5.0、ONNX Runtime 1.22.0 CPU、Mesa llvmpipe、`unitree_sdk2py 1.0.1` 和 `cyclonedds 0.10.2`。独立虚拟环境不继承系统或用户包，清空 `PYTHONPATH`，`find_spec('torch')` 返回 `None`。主控、虚拟桥、渲染子进程和分析器使用同一个无 torch 环境。

未改动受跟踪源码，未生成箱体资产。没有 `data/CarryBoxUnified/`、`data/OmniCarryBox/` 或外置 G1 STL。使用[仓库内置规格](../sim2real/assets/CarryBoxUnified/box_spec.json)和默认 CAD 几何，箱体为 0.34 × 0.30 × 0.28 m、0.75 kg，S3 覆盖为 0.40 kg。

**接电两轮均按交接命令设置 `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`。** `python -u tests/test_sim2real_deployment.py` 在 A / B 轮分别用时 21.053 / 20.208 s，均为 9/9 方法通过，无跳过。

| 用例 | 接电 A | 接电 B | 如何解读 |
| :--- | :--- | :--- | :--- |
| TC-08 | 730 步，`latched=True` | 730 步，`latched=True` | 均为最低骨盆 0.444 m、最高箱心 0.703 m、最终误差 8.0 cm |
| TC-09 | Loop p99 7.004 ms | Loop p99 8.276 ms | 内置源树外解压自检通过，另行核对独立包三条命令 |
| TC-10 | 残余倾角 0.002° | 残余倾角 0.002° | 在线标定单元用例通过 |
| TC-11 | 325 步，FSM / Loop p99 14.33 / 17.11 ms，LS 最大 1.2 ms，规划 8/8 | 324 步，14.68 / 21.52 ms，LS 最大 1.3 ms，规划 9/9 | 内置 UDP 双进程均进入 `CARRY_ACTIVE`、WD 0。两轮 FSM 均超过 14 ms，B 轮 Loop 超过 20 ms |
| TC-12 | PASS | PASS | 覆盖嵌套 reader、禁用 `Channel.Read(0)`、异步标定与锁存后的写入保护。[测试](../tests/test_sim2real_deployment.py#L795)直接调用锁存后再写指令，没有覆盖发送中途暂停进程的情况 |

源树执行 `python -u scripts/sim2real/orin_check.py --mode all --ddim_steps 4`。两轮 Py3.8 AST 14/14，tracker、generator_obs_encoder、generator_denoiser 均为 `opset=16, trt85_safe=True, forbidden=[]`。下表单位为 ms，反映本机 x86 CPU 性能。

| 离线检查 | Tracker p50 / p99 | Generator p50 / max | A* p50 | Loop p50 / p99 |
| :--- | :--- | :--- | :--- | :--- |
| 接电 A · 源树 | 1.386 / 2.500 | 18.50 / 23.37 | 2.672 | 4.157 / 8.269 |
| 接电 A · 独立包 | 1.213 / 2.216 | 17.45 / 21.75 | 1.385 | 3.150 / 7.349 |
| 接电 B · 源树 | 1.322 / 2.398 | 19.80 / 25.51 | 1.990 | 5.164 / 9.894 |
| 接电 B · 独立包 | 1.420 / 2.111 | 19.20 / 25.31 | 1.809 | 3.903 / 8.878 |

使用 `python -u scripts/sim2real/build_g1_runner_bundle.py` 构建 `fusion-g1-runner-v35b.tar.gz`，23 个文件、53.44 MiB，`REVISION.txt` 指向 `6e225a387e54`。归档 SHA-256 为 `ff8d80961ac38342b41f7744c037e86819450a29f90af0940e0c3770b0896bbb`。每轮重新解压至源树外同级目录，`SHA256SUMS` 校验 22/22，源树不在 `sys.path`，不可导入 `torch`、`sugar_rl` 或 `scripts.sim2sim`。依次执行 `bash run_real.sh preflight`（AST 13/13）、`bash run_real.sh check --ddim_steps 4`、`python -u scripts/sim2real/deploy_g1_onboard.py --help`。接电 A、B 均返回 `0 / 0 / 0`。

**供电与负载敏感。** 接电前完整套件有两次仅 TC-09 超时延预算，独立包的 `preflight` 与 `--help` 均通过，但 `check` 的 Tracker 或整环 p99 超标。接电后同一归档连续两次通过。保留全部观测，未放宽阈值。供电、调度和负载共同变化，不能将差异全部归因于供电。

<details>
<summary>全部离线试次与首次接电 orin_check 输出</summary>

“线程”指 OMP 与 MKL 环境变量。CPU 编号表示进程亲和性。后两列依次列出 Tracker / Loop p99，预算为 < 6 / < 14 ms。各次 Generator max 均 < 120 ms。横线表示该次只查独立包。

| 试次 | 套件 | TC-09 Loop p99 | TC-11 FSM / Loop p99 | 源树检查 | 独立包 check |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 初测 · 1 线程 | 8/9 | 34.703 | 23.14 / 37.95 | PASS 4.511 / 11.358 | FAIL 6.550 / 16.907 |
| 重跑 · 1 线程 | 9/9 | 10.512 | 20.33 / 32.01 | FAIL 5.842 / 14.834 | FAIL 4.031 / 16.264 |
| CPU 0,2,4,6 · 1 线程 | 9/9 | 12.277 | 19.96 / 30.48 | FAIL 3.839 / 22.014 | FAIL 5.285 / 20.852 |
| 单独复查包 · 1 线程 | — | — | — | — | FAIL 9.174 / 11.758 |
| 交接命令 · 2 线程 | 8/9 | 18.272 | 14.95 / 26.98 | FAIL 3.632 / 16.732 | FAIL 8.612 / 12.681 |
| 单独复查包 · 2 线程 | — | — | — | — | FAIL 3.343 / 18.146 |
| 包 CPU 2,4,6 · 2 线程 | — | — | — | — | FAIL 3.502 / 16.645 |
| 包 CPU 4,6 · 2 线程 | — | — | — | — | FAIL 7.549 / 25.156 |
| 交接命令重跑 · 2 线程 | 9/9 | 11.342 | 17.56 / 26.07 | FAIL 9.170 / 29.390 | FAIL 3.377 / 16.120 |
| 接电 A · 2 线程 | 9/9 | 7.004 | 14.33 / 17.11 | PASS 2.500 / 8.269 | PASS 2.216 / 7.349 |
| 接电 B · 2 线程 | 9/9 | 8.276 | 14.68 / 21.52 | PASS 2.398 / 9.894 | PASS 2.111 / 8.878 |

```text
[PREFLIGHT] Py3.8 AST: checked=14 ok=True
[ORIN_CHECK] Metrics: {"ddim_steps": 4, "tracker_p50_ms": 1.386, "tracker_p99_ms": 2.5, "generator_p50_ms": 18.5, "generator_max_ms": 23.37, "astar_p50_ms": 2.672, "loop_compute_p50_ms": 4.157, "loop_compute_p99_ms": 8.269}
  ONNX tracker                | opset=16 | trt85_safe=True | forbidden=[]
  ONNX generator_obs_encoder  | opset=16 | trt85_safe=True | forbidden=[]
  ONNX generator_denoiser     | opset=16 | trt85_safe=True | forbidden=[]
[ORIN_CHECK] OFFLINE CHECK PASSED!
  PC2 TensorRT 8.5.2 FP16 build commands:
    trtexec --onnx=sim2real/models/v35b_onnx/generator_obs_encoder.onnx --saveEngine=sim2real/models/v35b_trt_fp16/obs_encoder_fp16.engine --fp16
    trtexec --onnx=sim2real/models/v35b_onnx/generator_denoiser.onnx --saveEngine=sim2real/models/v35b_trt_fp16/denoiser_fp16.engine --fp16
```

末尾两行 `trtexec` 是工具输出的命令提示，未执行实机引擎构建。

</details>

#### 7.3.2 原生 DDS 首帧、时延与搬运结果

每次直接启动仓库内的 `virtual_g1_sim_bridge.py --transport dds` 与 `deploy_g1_onboard.py --lowlevel_transport dds`，两端都指定 `--dds_domain_id 1 --dds_interface lo`。每对进程单独使用仅有 `lo` 的网络命名空间。未设置 `CYCLONEDDS_URI`，无外部 DDS 适配、消息注入或 UDP 低层回退。沿用内置 UDP LIO 与 SHM 深度相机。全部无窗口，仿真 `--noise_scale 1.0 --action_delay_ms 12.0`，主控 DDIM 4，OMP、MKL、OpenBLAS 与 llvmpipe 均设为 1 线程。

接电 A / B 采用默认 CPU 调度。初测和分核对照另列。工具仅负责启动、记录、按键和发送暂停信号，S5 另做被动抓包。同步 2.65 s 后按 Enter，日志出现 `Placement latched -> SAFE_STAND` 后继续观察约 1.6 s 再按 `o`。未放箱且没有主动故障时，从同步算起最多观察 155 s（初测 88 s），到时按 `o` 结束。`operator_o_key` 仅表示退出方式。

**首帧 35/35 成功。** 从主控打印 `Waiting for first valid LowState` 到 `LowState synced!` 为 2.31～16.52 ms，接电 A / B 的 12 次为 2.34～4.74 ms。若从 `Ready ... Connecting` 算起，35 次为 449.26～881.66 ms，含初始化。时间来自同一单调时钟记录的控制台输出。每次均收到 LowCmd，主控均进入 `CARRY_ACTIVE`，未复现启动互等。35 次均无写失败。排除 10 次主动注入暂停后，24/25 次 WD 为 0，例外是分核 2 的 S1。[读端](../scripts/sim2real/deploy_g1_onboard.py#L657)用非阻塞 `take(8)`，[仿真桥](../scripts/sim2real/virtual_g1_sim_bridge.py#L643)在首次轮询 LowCmd 前已发布 LowState。

**运行时延仍超预算。** 接电 A / B 的 8 次 S1～S4 中，FSM p99 有 3/8 低于 14 ms，Loop p99 有 0/8 低于 20 ms。共 1,491 / 36,901 个采样步的 Loop 达到或超过 20 ms，8 次 WD 和写失败均为 0。仿真时间 / 墙钟时间为 0.721～0.884，本机未持续实时运行。短时 S5 在 A / B 中均满足 p99 预算，但注入暂停时 Loop 最大值达 1.22 s。只看 p99 会漏掉单次长停顿。

表中同步从 `Waiting` 算起。“LS 最大”为[读端距上次取到有效 LowState 的时间](../scripts/sim2real/deploy_g1_onboard.py#L815)，新样本记 0。桥端最大发布间隔另见 `max_ls_dt`（全组 8.88～38.08 ms），两者均不能直接度量端到端网络时延。XY / C2 为仿真结束时箱心平面误差和按 180° 对称折算的朝向误差，可能包含退出阻尼后的位移。障碍 / 接触为最大确认数和存在杂物接触的物理子步数。

| DDS 会话 | 同步 ms | FSM / Loop p99 ms | LS 最大 ms | WD / 写失败 | 末帧 XY cm / C2 ° | 障碍 / 接触 | 结果或退出原因 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 接电 A S1 | 2.49 | 12.864 / 20.865 | 2.46 | 0 / 0 | 22.84 / 16.53 | 0 / 0 | `roll_exceeded(47.1deg)` |
| 接电 A S2 | 4.20 | 13.018 / 22.816 | 0.00 | 0 / 0 | 23.14 / 64.56 | 0 / 0 | `锁定放箱` |
| 接电 A S3 | 3.15 | 14.034 / 24.828 | 0.00 | 0 / 0 | 23.75 / 34.08 | 0 / 0 | `锁定放箱` |
| 接电 A S4 | 3.41 | 16.978 / 30.242 | 0.00 | 0 / 0 | 34.82 / 21.36 | 9 / 513 | `观察截止按 o` |
| 接电 A S5 按键 | 4.74 | 7.388 / 13.907 | 0.00 | 0 / 0 | 90.00 / 0.00 | 0 / 0 | `operator_o_key` |
| 接电 A S5 暂停 | 2.34 | 7.014 / 14.347 | 0.00 | 0 / 0 | 70.32 / 9.98 | 0 / 0 | `control_loop_stall(1222.1ms>120.0ms)` |
| 接电 B S1 | 2.74 | 16.514 / 30.854 | 2.74 | 0 / 0 | 13.60 / 8.11 | 0 / 0 | `pitch_exceeded(-35.8deg)` |
| 接电 B S2 | 3.49 | 16.677 / 28.454 | 21.71 | 0 / 0 | 5.51 / 68.28 | 0 / 0 | `锁定放箱` |
| 接电 B S3 | 2.75 | 19.922 / 41.543 | 2.80 | 0 / 0 | 17.86 / 8.67 | 0 / 0 | `锁定放箱` |
| 接电 B S4 | 2.49 | 12.854 / 22.428 | 0.00 | 0 / 0 | 150.11 / 29.59 | 4 / 22 | `pitch_exceeded(-36.7deg)` |
| 接电 B S5 按键 | 3.36 | 7.497 / 13.970 | 0.00 | 0 / 0 | 90.00 / 0.00 | 0 / 0 | `operator_o_key` |
| 接电 B S5 暂停 | 3.05 | 7.432 / 14.846 | 3.05 | 2 / 0 | 81.76 / 9.76 | 0 / 0 | `lowcmd_watchdog_latched` |

<details>
<summary>初测及两轮分核对照 · S1～S4 共 12 次</summary>

初测使用默认调度。两轮分核用 `taskset` 将虚拟桥及其子进程限制在逻辑 CPU 0～3，主控在 4～7。分核 2 已接电。12 次的 Loop p99 均超预算。分核 2 的 S1 在没有注入暂停时记录 Loop 最大 139.09 ms，WD 2，转入 `lowcmd_watchdog_latched`。其余 11 次 WD 0。分核 1 的 S3 箱高峰值仅 0.266 m，未满足持箱按键条件。分核 2 的 S3 已持箱暂停并恢复，到 155 s 仍未锁定放箱。

| DDS 会话 | 同步 ms | FSM / Loop p99 ms | LS 最大 ms | WD / 写失败 | 末帧 XY cm / C2 ° | 障碍 / 接触 | 结果或退出原因 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 初测 S1 | 8.85 | 18.220 / 33.366 | 0.00 | 0 / 0 | 6.94 / 10.03 | 0 / 0 | `roll_exceeded(-49.1deg)` |
| 初测 S2 | 5.22 | 19.243 / 35.617 | 0.00 | 0 / 0 | 38.93 / 34.04 | 0 / 0 | `观察截止按 o` |
| 初测 S3 | 6.79 | 20.628 / 35.683 | 0.00 | 0 / 0 | 13.87 / 10.48 | 0 / 0 | `roll_exceeded(53.6deg)` |
| 初测 S4 | 6.04 | 26.432 / 37.684 | 0.00 | 0 / 0 | 116.62 / 90.00 | 4 / 527 | `roll_exceeded(47.7deg)` |
| 分核 1 S1 | 12.80 | 21.815 / 33.587 | 0.00 | 0 / 0 | 8.69 / 17.13 | 0 / 0 | `锁定放箱` |
| 分核 1 S2 | 3.49 | 28.998 / 40.906 | 0.00 | 0 / 0 | 95.25 / 44.67 | 0 / 0 | `pitch_exceeded(-37.6deg)` |
| 分核 1 S3 | 5.28 | 16.381 / 28.131 | 0.00 | 0 / 0 | 113.25 / 38.14 | 0 / 0 | `观察截止按 o` |
| 分核 1 S4 | 16.52 | 26.544 / 33.616 | 0.00 | 0 / 0 | 116.62 / 90.00 | 4 / 403 | `pitch_exceeded(-36.1deg)` |
| 分核 2 S1 | 3.54 | 16.935 / 25.427 | 0.00 | 2 / 0 | 82.33 / 1.07 | 0 / 0 | `lowcmd_watchdog_latched` |
| 分核 2 S2 | 2.37 | 18.625 / 34.119 | 0.00 | 0 / 0 | 70.29 / 42.76 | 0 / 0 | `roll_exceeded(-45.7deg)` |
| 分核 2 S3 | 2.79 | 21.047 / 39.098 | 0.00 | 0 / 0 | 8.50 / 12.58 | 0 / 0 | `观察截止按 o` |
| 分核 2 S4 | 3.27 | 19.513 / 31.679 | 0.00 | 0 / 0 | 119.07 / 84.62 | 4 / 136 | `pitch_exceeded(-35.1deg)` |

</details>

**S1 直行。** 接电 A / B 都曾抱起并将箱子送近目标。抬箱后在箱心高度不超过 0.16 m 的 1 Hz 输出里，最小 XY 误差分别为 5.9 / 10.4 cm。两次均未锁定放箱，在第 153.10 / 117.94 s 因横滚 47.1° / 俯仰 −35.8° 退出。只有分核 1 在第 41.64 s 进入 `SAFE_STAND`，5 次共成功 1 次。

**S2 在线标定。** `rot90`，注入 `--calib_err_rpy_deg 1.30 5.52 0.0`。进入 `GROUND_VERIFY` 约 1 s 后按 `c`。5 次均保留 `Calibrated` 与 `[READY]`，内点数非零，倾角残差 < 1° 且高度残差绝对值 < 15 mm，全程 WD 0。每次读取结果后都删除了 `sim2real/configs/gemini335_calib.yaml`，所有会话启动前均确认该文件不存在。

| S2 | 内点数 | 残差 ° / mm | 按 c 到结果 ms | 窗口 FSM / Loop 最大 ms | 最大相邻时间戳差 ms | SAFE_STAND |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 接电 A | 3975 | 0.3447 / +9.56 | 99.29 | 5.296 / 10.994 | 20.117 | 是 |
| 接电 B | 3984 | 0.1356 / +6.16 | 162.75 | 6.260 / 13.865 | 20.363 | 是 |
| 初测 | 4241 | 0.2066 / +5.85 | 336.57 | 9.973 / 18.059 | 20.510 | 否 |
| 分核 1 | 3624 | 0.1564 / -0.11 | 236.92 | 8.370 / 16.037 | 20.866 | 否 |
| 分核 2 | 3713 | 0.0641 / -1.60 | 347.57 | 19.399 / 36.646 | 36.651 | 否 |

时间窗口从按键前一帧到输出标定结果后的第一帧。A / B 的控制步未被 99 / 163 ms 的后台标定阻塞。分核 2 的窗口内出现 36.65 ms 长步，无法据此断定由标定引起。

**S2 的状态与朝向要分开判断。** 初始箱朝向 90°，场景及主控目标为 0°。A / B 都完成 `rot90` 抱起、搬运和放箱，但接近锁定时仍分别偏 32.6° / 68.3°。[放箱判定](../scripts/sim2real/policy_runtime.py#L1042)检查抬箱历史、估计箱高与速度、平面距离、骨盆和脚踝高度，[默认要求](../scripts/sim2real/policy_runtime.py#L345)估计平面距离小于 0.55 m 并连续满足 10 帧，未检查朝向。`SAFE_STAND` 不能证明完成了 90° 转向。下表取每次放箱日志附近最近的一条 1 Hz 仿真真值，时差相对进入该状态的 NPZ 时间，不代表精确触发帧。

| 已锁定放箱 | 进入 SAFE_STAND s | 仿真采样 s | 时差 s | 箱高 m | 当时 XY cm / C2 ° | 结束 XY cm / C2 ° |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 接电 A S2 | 76.80 | 64 | -0.611 | 0.150 | 10.9 / 32.6 | 23.14 / 64.56 |
| 接电 A S3 | 120.12 | 93 | +0.358 | 0.153 | 10.3 / 8.5 | 23.75 / 34.08 |
| 接电 B S2 | 75.94 | 58 | +0.411 | 0.150 | 5.5 / 68.3 | 5.51 / 68.28 |
| 接电 B S3 | 26.04 | 20 | +0.533 | 0.140 | 17.9 / 8.7 | 17.86 / 8.67 |
| 分核 1 S1 | 41.64 | 29 | -0.394 | 0.140 | 8.7 / 17.1 | 8.69 / 17.13 |

**S3 持箱暂停。** `--box_mass 0.40`，在途中箱心高于 0.52 m 时按 `p`，进入 `PAUSED_STAND` 3 s 后再按 `p`。接电两轮均记录 `holding_box=True`，暂停全段 `contact_intent=1`，没有掉箱或重新锚定的记录。恢复相邻两帧的估计目标距离分别变化 0.105 / 0.119 cm，随后都进入 `SAFE_STAND`。

| S3 | 两次按键 / 状态持续 s | 暂停帧数 / 恢复索引 | 暂停箱高采样 m | 恢复前后距离 cm | 续搬单步最大变化 cm | 臂部命令最大极差 rad |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 接电 A | 3.032 / 3.014 | 144 / 719 | 0.680、0.687 | 51.333 → 51.228 | 6.464 | 0.482 |
| 接电 B | 3.023 / 3.021 | 143 / 726 | 0.684 | 53.260 → 53.141 | 7.335 | 0.715 |

NPZ 记录的是估计目标距离及低层 `q_cmd_sdk`。上表最后一列取暂停时 SDK 15～28 号关节各自的最大值减最小值，再选其中最大者。可确认持箱、暂停和续搬，日志没有保存[高层锁臂参考](../scripts/sim2real/policy_runtime.py#L547)或完整目标坐标，无法逐帧验证两者恒定。

**S4 避障。** 按交接参数启动 `rot90 --clutter` 和 `--move_xy 1.00 -0.60 --enable_avoidance`，5 次均实际使用 `rot90_clutter`，目标净距 0.162 m，5 次均有杂物接触且未进入 `SAFE_STAND`。接电 A 确认数峰值 9，仿真第 38、39、40 秒的箱高为 0.637、0.637、0.646 m，接触累计从 155 增至 369、438 子步，持箱阶段已违反[交接文档第 2.4 节的零接触要求](SIM2SIM_AND_DEPLOY_HANDOFF.md)。第 113 秒真值箱高 0.140 m，距目标 34.9 cm。相邻 NPZ 第 7543 帧（从 0 计，早 1.95 ms）仍为 `CARRY_ACTIVE`，估计距离 69.78 cm，`contact_intent=0.9994`。观察至上限后按 `o`。接电 B 确认数峰值 4，箱高最高 0.262 m，俯仰超限退出。接触计数未列出接触物体身份，无法单凭该字段确认蓝箱是否误抓。

#### 7.3.3 S5 按键急停及 1.2 s 暂停恢复

**恢复时仍可能先发出一条旧指令。** 5 次按键与 10 次整进程暂停均在 `CARRY_ACTIVE` 单独触发。只在该会话隔离回环上被动抓包，结束后用 SDK 的 `LowCmd_` IDL 解析 RTPS DATA，核对前 29 个受控关节的原始 `kp / kd` 字段与 SDK CRC。共核验 14,899 个 LowCmd，各会话序号连续、无重复，抓包内核丢包为 0。下列时差从写入按键或发送 `SIGCONT` 前的时间戳量到回环抓包时间，包含进程调度。用 RTPS 源时间戳交叉检查发出顺序。

**按 `o`。** 5 次均在接收按键后的首个状态机更新转入 `DAMPING_HOLD`，原因是 `operator_o_key`。下表列出从输入到首个全 29 关节 `kp=0, kd=8` 包的实际时延。5 次中有 3 次超过名义 20 ms 周期。主控尚未处理完按键时仍可观察到常规 100 Hz 包。没有观察到首个阻尼包之后再次出现非零 `kp`。

| 按键会话 | 相邻两帧的 LowState 时间相对按键 ms | 首个阻尼包 ms | 按键后、阻尼前的非零 kp 包 | 从首个阻尼包到退出 | WD |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 初测 | -4.72 / +15.59 | 22.097 | 2 | 326 | 0 |
| 复核 1 | -6.10 / +13.62 | 20.066 | 2 | 425 | 0 |
| 复核 2 | -10.62 / +9.33 | 14.191 | 1 | 423 | 0 |
| 接电 A | -6.03 / +13.92 | 22.312 | 2 | 505 | 0 |
| 接电 B | -17.92 / +2.13 | 7.734 | 1 | 506 | 0 |

**暂停与恢复。** `SIGSTOP` 到 `SIGCONT` 实测 1201.19～1201.62 ms，期间没有 LowCmd。虚拟桥的 1 Hz 日志有 6 次采到暂停期间 `cmd_age` 为 354～1108 ms 的样本，超过[接收端 150 ms 超时线](../scripts/sim2real/virtual_g1_sim_bridge.py#L680)。其余 4 次暂停区间没有对应的 1 Hz 输出，抓包仅核实发送端。恢复后 4/10 次各出现 1 个非零 `kp` 首包，这 4 个包的 29 个关节均有非零 `kp`，峰值 99.0984，逐关节 `kp / kd` 与暂停前末包相同。四次均从第二包开始阻尼。全部 4,556 个自首个阻尼包起的命令均为 `kp=0, kd=8`。每次持续观察到退出，跨度 3.242～5.030 s。有限观测只能确认这段时间内的锁存。

下表中“漏包 / 恢复包”指从 `SIGCONT` 到退出间含非零 `kp` 的包数 / 所有 LowCmd 包数。“序号 @ 时差”按会话从头编号，单位 ms。额外复核错开暂停相位，在已停住的本地进程上只读采集 Python 栈。

| 暂停会话 | 停顿 ms | 停住时 TX 位置 | WD | 漏包 / 恢复包 | 恢复首包序号 @ 时差 | 阻尼首包序号 @ 时差 | 连续阻尼包 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 初测 | 1201.30 | 未采栈 | 1 | 1 / 327 | 609 @ +2.687 | 610 @ +8.299 | 326 |
| 复核 1 | 1201.28 | CRC | 1 | 1 / 426 | 550 @ +1.185 | 551 @ +2.775 | 425 |
| 复核 2 | 1201.28 | 等待下一拍 | 2 | 0 / 425 | 538 @ +7.826 | 538 @ +7.826 | 425 |
| 复核 3 | 1201.19 | 等待下一拍 | 3 | 0 / 426 | 572 @ +12.763 | 572 @ +12.763 | 426 |
| 复核 4 | 1201.49 | CRC | 3 | 1 / 430 | 550 @ +12.631 | 551 @ +17.297 | 429 |
| 接电 A | 1201.62 | 未采栈 | 0 | 0 / 505 | 509 @ +3.430 | 509 @ +3.430 | 505 |
| 接电 B | 1201.29 | 等待下一拍 | 2 | 0 / 505 | 505 @ +3.342 | 505 @ +3.342 | 505 |
| 接电 C | 1201.50 | 等待下一拍 | 0 | 0 / 505 | 514 @ +8.325 | 514 @ +8.325 | 505 |
| 接电 D | 1201.30 | 写出前 L920 | 1 | 1 / 506 | 508 @ +0.925 | 509 @ +2.091 | 505 |
| 接电 E | 1201.27 | 等待下一拍 | 2 | 0 / 505 | 611 @ +3.885 | 611 @ +3.885 | 505 |

**可复现的发送时序。** 初测 `#609` 的 RTPS 源时间与抓包时间分别在 `SIGCONT` 后 0.796 / 2.687 ms，`kp_max=99.0984`，`#610` 才是全关节阻尼。复核 1、4 均停在 [CRC 计算](../scripts/sim2real/deploy_g1_onboard.py#L919)，接电 D 停在[写出调用](../scripts/sim2real/deploy_g1_onboard.py#L920)（`#508` 在恢复后 0.925 ms 到达，`#509` 在 2.091 ms 转入阻尼），三次的恢复首包均带有非零增益。其余 5 份停在[等待下一拍](../scripts/sim2real/deploy_g1_onboard.py#L966)的线程栈对应的恢复首包均为阻尼。初测和接电 A 不采栈。

[TX 线程](../scripts/sim2real/deploy_g1_onboard.py#L946)在锁内选择并复制指令，随后调用 `_publish_once`。[写锁](../scripts/sim2real/deploy_g1_onboard.py#L887)使各次发送串行执行，写出前没有再次核对指令时效。如果进程暂停在复制与写出之间，恢复后已选出的旧指令可以先写出，再运行新一轮超时判断。[主循环](../scripts/sim2real/deploy_g1_onboard.py#L1897)和 TX 线程都能先触发锁存，WD 是 TX 过期计数。接电 A 的 WD 为 0，退出原因仍是 `control_loop_stall`。建议在 TC-12 中覆盖发送中途暂停与恢复，验证最终写出前的指令时效和锁存状态，并独立验证接收端拒收过期命令。验收应继续逐包区分恢复首包和锁存后的包。

#### 7.3.4 原始诊断表（35 组）

每次保存黑匣子后，使用 `python -u scripts/sim2real/analyze_run_npz.py <run.npz> --sim_truth <对应真值.json>` 生成下表，加 `--json` 读取汇总数据。对 35 对输入各重算一次，两种格式共 70 份输出与首次结果逐字节一致。共 72,525 个采样步，NPZ 数值字段均为有限值，独立重算 FSM 和 Loop p99 与 JSON 一致。折叠区只调整标题层级，保留工具的数值精度和默认目标列。S5 有意触发阻尼，不能套用工具的常规搬运终态目标。

<details>
<summary>接电 A · S1～S5（6 组）</summary>

**接电 A S1** · `session_20261227-002329/run.npz` · `s1_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `7632` steps (`153.10 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(47.1deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `4.34 / 12.86 / 29.31 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `8.94 / 20.86 / 43.52 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `103.79 / 423.42 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 2.46 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `310 / 309` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `6.45 rad/s` / `1.967 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.076 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `0.2 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.369m (all=0.257m)`, `max_obj_z=0.724m`, `final_err=22.8cm`, `c2_err=16.5deg`, `clutter_contacts=0`, `max_ls_dt=22.5ms`

**接电 A S2** · `session_20261227-002451/run.npz` · `s2_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `3900` steps (`78.42 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `4.83 / 13.02 / 31.19 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `10.03 / 22.82 / 57.38 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `108.03 / 316.06 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `149 / 148` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `7.28 rad/s` / `2.121 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.171 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `1.8 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.444m (all=0.418m)`, `max_obj_z=0.705m`, `final_err=23.1cm`, `c2_err=64.6deg`, `clutter_contacts=0`, `max_ls_dt=16.2ms`

**接电 A S3** · `session_20261227-002657/run.npz` · `s3_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `6035` steps (`121.74 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> PAUSED_STAND -> CARRY_ACTIVE -> SAFE_STAND -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.14 / 14.03 / 40.04 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `10.85 / 24.83 / 59.72 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `144.96 / 499.04 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `235 / 233` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `5.46 rad/s` / `1.938 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.072 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `3.3 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.446m (all=0.248m)`, `max_obj_z=0.724m`, `final_err=23.8cm`, `c2_err=34.1deg`, `clutter_contacts=0`, `max_ls_dt=15.7ms`

**接电 A S4** · `session_20261227-002937/run.npz` · `s4_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `7595` steps (`155.01 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.63 / 16.98 / 49.75 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `11.86 / 30.24 / 68.46 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `48.79 / 429.97 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `561 / 561` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `7.90 rad/s` / `1.920 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.173 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `0.1 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `9` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.439m (all=0.288m)`, `max_obj_z=0.709m`, `final_err=34.8cm`, `c2_err=21.4deg`, `clutter_contacts=513`, `max_ls_dt=16.9ms`

**接电 A S5 按键** · `session_20261227-002951/run.npz` · `s5o_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `279` steps (`5.56 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `3.39 / 7.39 / 8.92 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `6.27 / 13.91 / 15.89 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `23.28 / 45.50 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.50 rad/s` / `0.652 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.070 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.749m (all=0.139m)`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`, `max_ls_dt=13.6ms`

**接电 A S5 暂停** · `session_20261227-003005/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `255` steps (`6.28 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `control_loop_stall(1222.1ms>120.0ms)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `2.46 / 7.01 / 8.00 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `3.87 / 14.35 / 1222.07 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `25.62 / 55.22 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.60 rad/s` / `0.635 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.747 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.749m (all=0.242m)`, `max_obj_z=0.141m`, `final_err=70.3cm`, `c2_err=10.0deg`, `clutter_contacts=0`, `max_ls_dt=10.1ms`

</details>

<details>
<summary>接电 B · S1～S5（6 组）</summary>

**接电 B S1** · `session_20261227-003237/run.npz` · `s1_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `5795` steps (`117.94 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `pitch_exceeded(-35.8deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.38 / 16.51 / 33.31 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `11.42 / 30.85 / 69.47 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `72.65 / 391.95 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 2.74 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `233 / 233` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `6.99 rad/s` / `2.129 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.116 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `0.1 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.140m (all=0.092m)`, `max_obj_z=0.726m`, `final_err=13.6cm`, `c2_err=8.1deg`, `clutter_contacts=0`, `max_ls_dt=16.2ms`

**接电 B S2** · `session_20261227-003358/run.npz` · `s2_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `3815` steps (`77.56 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.29 / 16.68 / 45.78 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `11.25 / 28.45 / 68.89 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `129.89 / 380.28 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 21.71 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `145 / 145` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `5.05 rad/s` / `2.173 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.163 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `0.2 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.450m (all=0.270m)`, `max_obj_z=0.746m`, `final_err=5.5cm`, `c2_err=68.3deg`, `clutter_contacts=0`, `max_ls_dt=23.1ms`

**接电 B S3** · `session_20261227-003430/run.npz` · `s3_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `1325` steps (`27.66 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> PAUSED_STAND -> CARRY_ACTIVE -> SAFE_STAND -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.42 / 19.92 / 40.34 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `11.43 / 41.54 / 67.62 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `59.23 / 770.35 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 2.80 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `38 / 38` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `6.09 rad/s` / `2.288 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.149 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `3.1 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.453m (all=0.388m)`, `max_obj_z=0.727m`, `final_err=17.9cm`, `c2_err=8.7deg`, `clutter_contacts=0`, `max_ls_dt=16.3ms`

**接电 B S4** · `session_20261227-003450/run.npz` · `s4_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `804` steps (`16.16 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `pitch_exceeded(-36.7deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.30 / 12.85 / 37.73 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `10.93 / 22.43 / 42.87 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `50.76 / 208.55 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `44 / 44` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `5.45 rad/s` / `0.892 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.177 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `95.1 cm` / `0.01` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `4` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.435m (all=0.273m)`, `max_obj_z=0.262m`, `final_err=150.1cm`, `c2_err=29.6deg`, `clutter_contacts=22`, `max_ls_dt=8.9ms`

**接电 B S5 按键** · `session_20261227-003503/run.npz` · `s5o_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `252` steps (`5.02 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `2.64 / 7.50 / 7.93 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `4.34 / 13.97 / 15.13 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `25.82 / 57.41 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.77 rad/s` / `0.691 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.065 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.750m (all=0.146m)`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`, `max_ls_dt=14.8ms`

**接电 B S5 暂停** · `session_20261227-003518/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `253` steps (`6.24 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowcmd_watchdog_latched` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `2.24 / 7.43 / 11.06 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `3.47 / 14.85 / 1221.61 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `26.38 / 65.34 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 3.05 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `2 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.58 rad/s` / `0.692 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.814 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.749m (all=0.142m)`, `max_obj_z=0.142m`, `final_err=81.8cm`, `c2_err=9.8deg`, `clutter_contacts=0`, `max_ls_dt=15.5ms`

</details>

<details>
<summary>初测 · S1～S5（6 组）</summary>

**初测 S1** · `session_20261227-000058/run.npz` · `s1_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `2733` steps (`56.01 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(-49.1deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.48 / 18.22 / 47.51 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `11.89 / 33.37 / 58.53 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `46.86 / 411.08 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `104 / 104` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `6.67 rad/s` / `1.862 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.115 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `2.3 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.403m (all=0.177m)`, `max_obj_z=0.706m`, `final_err=6.9cm`, `c2_err=10.0deg`, `clutter_contacts=0`, `max_ls_dt=22.4ms`

**初测 S2** · `session_20261227-000232/run.npz` · `s2_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `4272` steps (`88.01 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.51 / 19.24 / 36.09 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `12.00 / 35.62 / 69.17 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `101.93 / 472.85 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `167 / 167` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `8.10 rad/s` / `1.926 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.159 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `0.2 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.445m (all=0.445m)`, `max_obj_z=0.692m`, `final_err=38.9cm`, `c2_err=34.0deg`, `clutter_contacts=0`, `max_ls_dt=27.5ms`

**初测 S3** · `session_20261227-000352/run.npz` · `s3_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `3544` steps (`73.77 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> PAUSED_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(53.6deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.51 / 20.63 / 38.51 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `12.09 / 35.68 / 66.29 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `161.69 / 527.64 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `133 / 133` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `7.23 rad/s` / `2.282 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.081 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `1.6 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.377m (all=0.203m)`, `max_obj_z=0.736m`, `final_err=13.9cm`, `c2_err=10.5deg`, `clutter_contacts=0`, `max_ls_dt=19.7ms`

**初测 S4** · `session_20261227-000415/run.npz` · `s4_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `760` steps (`15.97 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(47.7deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `6.05 / 26.43 / 42.67 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `13.85 / 37.68 / 60.06 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `68.50 / 411.31 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `43 / 43` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `14.88 rad/s` / `1.436 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.146 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `94.5 cm` / `0.01` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `4` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.345m (all=0.345m)`, `max_obj_z=0.140m`, `final_err=116.6cm`, `c2_err=90.0deg`, `clutter_contacts=527`, `max_ls_dt=20.2ms`

**初测 S5 按键** · `session_20261227-000429/run.npz` · `s5o_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `259` steps (`5.21 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.43 / 19.54 / 31.93 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `9.74 / 25.51 / 35.24 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `42.84 / 92.61 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.73 rad/s` / `0.681 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.061 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.749m (all=0.168m)`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`, `max_ls_dt=17.0ms`

**初测 S5 暂停** · `session_20261227-000446/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `240` steps (`8.01 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowcmd_watchdog_latched` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `9.66 / 35.78 / 1232.27 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `20.29 / 60.00 / 1252.77 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `144.02 / 331.31 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `1 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `1 / 1` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `3.00 rad/s` / `0.587 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.719 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.3 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.750m (all=0.158m)`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`, `max_ls_dt=38.1ms`

</details>

<details>
<summary>分核 1 · S1～S4（4 组）</summary>

**分核 1 S1** · `session_20261227-001301/run.npz` · `s1_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `2087` steps (`43.27 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.55 / 21.82 / 47.90 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `12.22 / 33.59 / 61.57 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `79.73 / 567.59 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `74 / 74` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `5.02 rad/s` / `2.360 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.118 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `1.3 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.453m (all=0.453m)`, `max_obj_z=0.733m`, `final_err=8.7cm`, `c2_err=17.1deg`, `clutter_contacts=0`, `max_ls_dt=25.2ms`

**分核 1 S2** · `session_20261227-001321/run.npz` · `s2_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `583` steps (`12.44 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `pitch_exceeded(-37.6deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `6.41 / 29.00 / 35.97 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `13.13 / 40.91 / 82.54 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `62.88 / 370.86 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `14 / 14` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `7.70 rad/s` / `1.363 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.135 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `70.7 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.137m (all=0.103m)`, `max_obj_z=0.209m`, `final_err=95.2cm`, `c2_err=44.7deg`, `clutter_contacts=0`, `max_ls_dt=20.1ms`

**分核 1 S3** · `session_20261227-001601/run.npz` · `s3_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `7621` steps (`155.01 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.31 / 16.38 / 65.61 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `11.20 / 28.13 / 94.28 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `22.11 / 140.58 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `309 / 309` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `5.75 rad/s` / `2.019 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.116 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `1.4 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.453m (all=0.169m)`, `max_obj_z=0.266m`, `final_err=113.2cm`, `c2_err=38.1deg`, `clutter_contacts=0`, `max_ls_dt=20.7ms`

**分核 1 S4** · `session_20261227-001622/run.npz` · `s4_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `677` steps (`14.10 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `pitch_exceeded(-36.1deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.96 / 26.54 / 39.20 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `12.85 / 33.62 / 45.15 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `60.13 / 142.39 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `35 / 35` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `5.84 rad/s` / `1.172 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.185 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `98.4 cm` / `0.01` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `4` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.318m (all=0.108m)`, `max_obj_z=0.140m`, `final_err=116.6cm`, `c2_err=90.0deg`, `clutter_contacts=403`, `max_ls_dt=16.1ms`

</details>

<details>
<summary>分核 2 · S1～S4（4 组）</summary>

**分核 2 S1** · `session_20261227-003620/run.npz` · `s1_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `528` steps (`10.74 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowcmd_watchdog_latched` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `4.49 / 16.93 / 25.14 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `8.40 / 25.43 / 139.09 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `26.16 / 340.72 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `2 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `14 / 13` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `3.57 rad/s` / `1.918 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.148 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `72.2 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.453m (all=0.453m)`, `max_obj_z=0.673m`, `final_err=82.3cm`, `c2_err=1.1deg`, `clutter_contacts=0`, `max_ls_dt=26.5ms`

**分核 2 S2** · `session_20261227-003637/run.npz` · `s2_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `661` steps (`13.50 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `roll_exceeded(-45.7deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.26 / 18.62 / 42.02 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `10.71 / 34.12 / 63.34 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `41.08 / 330.33 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `16 / 16` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `4.65 rad/s` / `1.411 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.131 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `79.0 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.283m (all=0.138m)`, `max_obj_z=0.245m`, `final_err=70.3cm`, `c2_err=42.8deg`, `clutter_contacts=0`, `max_ls_dt=15.4ms`

**分核 2 S3** · `session_20261227-003916/run.npz` · `s3_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `7414` steps (`155.02 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> PAUSED_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.72 / 21.05 / 62.19 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `12.37 / 39.10 / 103.53 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `164.16 / 596.69 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `294 / 294` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `4.20 rad/s` / `1.914 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.067 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `8.7 cm` / `1.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.446m (all=0.124m)`, `max_obj_z=0.728m`, `final_err=8.5cm`, `c2_err=12.6deg`, `clutter_contacts=0`, `max_ls_dt=19.5ms`

**分核 2 S4** · `session_20261227-003935/run.npz` · `s4_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `731` steps (`14.98 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `pitch_exceeded(-35.1deg)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.53 / 19.51 / 37.71 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `11.70 / 31.68 / 58.83 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `66.26 / 143.46 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `39 / 39` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `4.50 rad/s` / `0.847 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.180 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `96.7 cm` / `0.01` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `4` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.473m (all=0.093m)`, `max_obj_z=0.151m`, `final_err=119.1cm`, `c2_err=84.6deg`, `clutter_contacts=136`, `max_ls_dt=14.6ms`

</details>

<details>
<summary>复核 1～4 · S5 按键与暂停（6 组）</summary>

**复核 1 S5 按键** · `session_20261227-000804/run.npz` · `s5o_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `278` steps (`5.78 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `6.30 / 21.18 / 26.05 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `10.38 / 31.69 / 45.48 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `54.01 / 149.99 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.84 rad/s` / `0.695 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.048 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.6 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.749m (all=0.149m)`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`, `max_ls_dt=24.2ms`

**复核 1 S5 暂停** · `session_20261227-000821/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `275` steps (`6.70 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowcmd_watchdog_latched` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.32 / 12.41 / 1207.85 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `8.88 / 26.86 / 1211.08 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `26.35 / 143.23 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `1 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.77 rad/s` / `0.693 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.823 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.9 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.561m (all=0.212m)`, `max_obj_z=0.142m`, `final_err=84.6cm`, `c2_err=5.4deg`, `clutter_contacts=0`, `max_ls_dt=21.6ms`

**复核 2 S5 按键** · `session_20261227-000930/run.npz` · `s5o_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `278` steps (`5.66 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_HOLD` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `operator_o_key` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.89 / 22.64 / 38.33 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `10.51 / 31.74 / 40.66 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `42.08 / 192.02 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.71 rad/s` / `0.713 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.060 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.749m (all=0.151m)`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`, `max_ls_dt=17.0ms`

**复核 2 S5 暂停** · `session_20261227-000838/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `273` steps (`6.78 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowcmd_watchdog_latched` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.28 / 20.82 / 40.54 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `8.78 / 37.37 / 1220.49 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `28.95 / 96.08 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `2 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `3.02 rad/s` / `0.662 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.837 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.9 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.749m (all=0.236m)`, `max_obj_z=0.140m`, `final_err=89.8cm`, `c2_err=0.3deg`, `clutter_contacts=0`, `max_ls_dt=19.4ms`

**复核 3 S5 暂停** · `session_20261227-000856/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `284` steps (`7.01 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowcmd_watchdog_latched` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `5.96 / 17.48 / 24.72 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `10.65 / 29.82 / 1238.77 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `50.19 / 161.41 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `3 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.71 rad/s` / `0.687 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.868 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.6 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.750m (all=0.143m)`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`, `max_ls_dt=23.1ms`

**复核 4 S5 暂停** · `session_20261227-000914/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `271` steps (`6.95 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowcmd_watchdog_latched` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `6.74 / 27.89 / 38.69 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `12.91 / 43.20 / 1260.75 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `62.45 / 294.50 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `3 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.88 rad/s` / `0.655 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.896 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `89.9 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.574m (all=0.142m)`, `max_obj_z=0.140m`, `final_err=90.0cm`, `c2_err=0.0deg`, `clutter_contacts=0`, `max_ls_dt=19.4ms`

</details>

<details>
<summary>接电 C～E · S5 暂停（3 组）</summary>

**接电 C S5 暂停** · `session_20261227-003532/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `255` steps (`6.33 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `control_loop_stall(1221.6ms>120.0ms)` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `3.38 / 17.01 / 17.94 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `5.35 / 30.35 / 1221.63 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `36.77 / 112.32 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `0 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.56 rad/s` / `0.717 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.815 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.748m (all=0.230m)`, `max_obj_z=0.142m`, `final_err=79.2cm`, `c2_err=7.0deg`, `clutter_contacts=0`, `max_ls_dt=12.5ms`

**接电 D S5 暂停** · `session_20261227-003546/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `255` steps (`6.28 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowcmd_watchdog_latched` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `1.86 / 7.75 / 8.95 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `2.97 / 13.72 / 1221.15 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `25.48 / 44.91 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 2.67 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `1 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.54 rad/s` / `0.661 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.888 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.749m (all=0.197m)`, `max_obj_z=0.143m`, `final_err=73.3cm`, `c2_err=10.9deg`, `clutter_contacts=0`, `max_ls_dt=10.1ms`

**接电 E S5 暂停** · `session_20261227-003601/run.npz` · `s5stall_truth.json`

##### Run Diagnostics (`run.npz`)

| Metric | Value | Budget / Target |
| :--- | :--- | :--- |
| Steps / Duration | `306` steps (`7.31 s`) | 50 Hz continuous |
| State Sequence | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> DAMPING_FAULT` | `PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND` |
| Fault / Exit Reason | `lowcmd_watchdog_latched` | Empty or operator `o`/`L2+B` |
| FSM Compute (`p50 / p99 / max`) | `3.29 / 9.95 / 1207.17 ms` | `p99 < 14.0 ms` (`INV-11`) |
| Full 50Hz Loop (`p50 / p99 / max`) | `5.99 / 24.71 / 1209.70 ms` | `< 20.0 ms` (zero blocking) |
| Async Vision (`p50 / p99`) | `22.72 / 45.27 ms` | Background worker (non-blocking) |
| LowState Age (`p99 / max`) | `0.00 / 0.00 ms` | `< 100.0 ms` (`INV-03`) |
| TX Watchdog Trips / Write Fails | `2 / 0` | `0 / 0` |
| Async Planner (`req / delivered`) | `2 / 2` | Non-zero in `CARRY_ACTIVE` |
| Max Joint Speed / Track Err | `2.53 rad/s` / `0.678 rad` | `< 28.0 rad/s` |
| Ankle High-Freq Jitter | `0.787 deg` | `< 0.50 deg` (no chatter) |
| Min Carry Goal Dist / Max Contact | `90.0 cm` / `0.00` | `< 15 cm`, `contact ~ 1.0` |
| Confirmed World Obstacles | `0` | `0` (Stage A) / `>=1` (Stage B) |

**Sim Truth**: `min_pz_active=0.749m (all=0.191m)`, `max_obj_z=0.145m`, `final_err=78.9cm`, `c2_err=5.7deg`, `clutter_contacts=0`, `max_ls_dt=14.5ms`

</details>

---

## 8. Round 4 开发机审核、根因定位与修复记录（2026-12-27）

> 对应审核对象：远程 Ubuntu 22.04 WSL2（`i5-10210U` 4 核、真实 `unitree_sdk2py 1.0.1` + `cyclonedds 0.10.2`、零 PyTorch、`--no_stl`）在 `commit fc552ee` 提交的 Section 7.3（Round 3，累计 35 组原生 DDS 双进程实测 + 2 组洁净克隆离线验证）。

### 8.1 Round 3 已完全收敛的核心里程碑（无需重复排障）

| 里程碑 | Round 3 远程实测结论 | 状态 |
| :--- | :--- | :--- |
| 洁净克隆零 PyTorch 离线门禁 (`TC-01~TC-12`, `orin_check`, 独立部署包) | 连续 A/B `9/9 PASS`（`21.05s / 20.21s`），独立解压包 `3/3 PASS` | **CLOSED** |
| 原生 `unitree_sdk2py 1.0.1` + `cyclonedds 0.10.2` 首包同步与零丢包 | **`35/35 = 100%` 秒连**（接电 `2.34 ~ 4.74 ms`），`0/35` 写失败，非注入用例 `24/25` `TX WD = 0` | **CLOSED** |
| S2 异步 `c` 键地面标定（零阻塞 + 真实 `num_inliers`） | **`5/5 PASS`**（`3975/3984` 内点，残差 `0.34° / +9.56 mm` 与 `0.14° / +6.16 mm`，标定窗 `Loop max = 10.99 / 13.86 ms`，`TX WD = 0`） | **CLOSED** |
| S3 `0.40 kg` 持箱 `p` 暂停与恢复 (`INV-10`) | **`2/2 PASS`**（3 秒持箱暂停 `box_z = 0.680~0.687 m`、`contact_intent = 1.0`、零掉箱、目标零跳变 `51.33 -> 51.23 cm`，均完成至 `SAFE_STAND`） | **CLOSED** |
| S5 阻尼锁存后持续防回弹 | 一旦切入阻尼，连续 `4,556 / 4,556` 包锁定 `kp=0, kd=8.0`，零回弹 | **CLOSED** |

### 8.2 Round 3 遗留 5 项阻塞/缺陷根因定位与 Round 4 修复清单

| 编号 | Round 3 远程实测现象（Section 7.3） | 精准根因 | Round 4 修复内容（已合入代码） |
| :--- | :--- | :--- | :--- |
| **F1** | **S5 `SIGSTOP/SIGCONT` 4/10 组首包漏出 1 包 `kp=99.1`**（Section 7.3.3，且栈帧锁定在 `CRC().Crc(cmd)` / `Write(cmd)` 之间） | `_tx_loop` 在检查 `age <= 120ms` 之后构造并计算 `CRC().Crc(cmd)`；若 `SIGSTOP` 恰好停在 `CRC()` 内或 `Write()` 前，恢复时已过 `120ms` 仍发出那 1 包陈旧 `kp=99.1`。 | 1. **`deploy_g1_onboard.py` (`UnitreeG1LowLevelBridge`)**：拆出 `_build_dds_lowcmd()` 与 `_is_stale_or_latched_now()`，在 **`CRC().Crc(cmd)` / UDP 打包之后、`Write(cmd)` / `sendto()` 之前紧邻复检**，一旦超时或已锁存当场丢弃陈旧包并替换为纯 `kp=0, kd=8.0` 阻尼包并永久锁存。<br>2. **`virtual_g1_sim_bridge.py`**：增加仿真接收侧纵深联锁 `rx_watchdog_latched`（释放吊架后收到超时指令即清空指令队列并永久拒收任何 `kp>0` 陈旧包，`summary_json` 新增 `rx_watchdog_latched` / `rx_rejected_stale_kp_cmds`）。<br>3. **`TC-12`** 新增在 `CRC.Crc()` 内注入 `150ms` 停顿的定向回归测试。 |
| **F2** | **S1 1/5 组在目标点蹲守 `118~153s` 才站起**（`pelvis_z=0.45m`，`box_err=0.1~0.2cm` 已放到位却迟迟不放手起身） | **`FastLioUdpReceiver.drain()` 漏乘 30° 腰部正向运动学！** 原代码直接用**骨盆** IMU 姿态 `R_imu` 覆写 `T_W_torso[:3,:3]`，忽略了 `kin.torso_rot_pelvis`（下蹲弯腰时 `waist_pitch` 高达 `+30°`），导致 `target_obj_pos_b` 出现 **`~34 cm` 虚假垂直/前后偏差**，让 Generator 误以为箱子未落位而原地蹲守。 | **`deploy_g1_onboard.py`**：`FastLioUdpReceiver.drain(imu_quat_wxyz=..., R_pelvis_torso=...)` 改为精确 50 Hz 合成 `R_torso_imu = R_pel @ R_pelvis_torso`，主循环先算 `kin_now` 再喂入 `lio_rx.drain()`（避免重复算 2 次 FK）；**`TC-12`** 新增 `+30°` 弯腰 `T_W_torso` 旋转精确性单测。实测 S1 放箱到完全站起从 `153s` 缩短为 **`1.0s`**！ |
| **F3** | **4 核 CPU 下 `Loop p99 = 20.9 ~ 41.5 ms`**（每拍 `Loop - FSM = +5 ~ +10 ms` 系统性延迟） | `DepthBoxEstimator.detect()`（`104~423 ms` NumPy/SciPy）运行在主进程 `threading.Thread` 中，每次持 Python GIL（默认 5 ms 切换间隔）抢占 50 Hz 主控循环；且 Stage A `BLIND_FK_LOCK` 抱箱行走期间仍在后台空转深度检测。 | **`deploy_g1_onboard.py`**：将 SHM 视觉彻底隔离至独立 **`multiprocessing.get_context("spawn")` 子进程 `_shm_vision_worker_proc`**（`OMP/MKL/OPENBLAS_NUM_THREADS=1`，`<1 KB` 轻量化 `mp.Pipe` 通信，在 `bridge.start_tx()` 之前完成 `"ready"` 握手杜绝冷启动卡顿），Stage A `BLIND_FK_LOCK` 切 `v_mode="idle"`，主进程设 `sys.setswitchinterval(0.001)`。本地实测 S1/S3 `Loop max` 降至 **`17.25~18.72 ms`**（全程零超 20 ms 预算！）。 |
| **F4** | **S2 `rot90` C2 朝向误差 `32.6° / 68.3°`**（仅位置达标，90° 箱未对齐目标 `0°`） | `PolicyRuntime`（`policy_runtime.py`）虽定义了 `_stage_done`，但遗漏了 `policy_runner.py` L2122–2238 的 **Pre-Placement Orientation Staging Carrot（放箱前朝向进近跑道引导）** 与动态障碍 C2 分支翻转；且 `settle_latch` 阈值略严于 `policy_runner.py`。 | **`policy_runtime.py`**：完整移植纯 NumPy 版放箱前朝向跑道引导（`_stage_done`、`_stage_L_torso`、混合目标角 `w_ori`）与动态 C2 障碍分支翻转，并与 `policy_runner.py` 统一 `settle_latch`（`effective_lift`、`est_obj_speed_mps < 0.15`、`pelvis_z >= 0.58`、`contact < 0.25`、`goal_c2_err_deg < 28.0`、漏桶衰减）；**`TC-12`** 新增 `rot90` 跑道引导侧向拉出单测。实测 S2 `rot90` 朝向误差从 `68.3°` 降至 **`6.5°`**（`7.7 cm`）！ |
| **F5** | **S4 `obs=9` 幻影障碍、绕障偶发蹭桌腿、`Box lost` 中断绕行与近箱误判已举起** | 1. 抱箱时被搬运箱/双臂被重复写入世界障碍图（`obs=4 -> 9`）；<br>2. 绕障大幅转头背对箱子超 12 帧时触发 `Box lost -> SEARCH_AND_STAND`；<br>3. `policy_runtime.py` 仅每 12 拍（240 ms）才刷新一次空手避障位姿（而非 `policy_runner.py` 的 50 Hz 实时刷新），且用箱心而非箱前缘判遮挡导致背面 `blue_crate` 误解锁 `_empty_native_latch`；<br>4. 近箱底边裁切单帧深度毛刺（`est_obj_z > 0.20 m`）在空手直立时误置 `has_lifted_box=True`。 | 1. **`deploy_g1_onboard.py`**：持箱期 `_ingest_obstacles_w()` 排除半径提至 `min_rob_d=0.72m / min_box_d=0.55m`（彻底消除幻影障碍，稳定 **`obs=4`**）；绕障期 `in_detour_blind` 屏蔽 `Box lost` 误中止与误重锚。<br>2. **`policy_runtime.py`**：空手避障与 `_active_empty_avoid_pose_b` 提升至 **50 Hz 同步刷新**，对齐 `policy_runner.py` 参数（`r_hard=0.43, r_soft=0.61, lookahead=0.62` + `goal_shifted` + `_path_remaining_clear_w` + 箱前缘 `p_front_w` 弦隙判据）；增加 `has_lifted_box` 物理门控（`BLIND_FK_LOCK` 或 `contact >= 0.25` 方允许 `+0.06m` 举起锁存，否则需 `+0.16m` 强过滤）并加入 **`TC-12`** 回归单测。实测 S4 `rot90_clutter` 全程 **`obs=4`、`clutter=0`、落点 `15.0 cm`、朝向 `2.5°` 直达 `SAFE_STAND`**！ |

### 8.3 Round 4 本地开发机全量验收数据（Windows 11, CPU ONNX, `--no_stl`）

#### (a) 6/6 全量自动化测试套件（Suite 1~3 经 `sitecustomize.py` 严格屏蔽 `torch / sugar_rl / sugar_il`）

| 套件 | 模式 | 结果 | 关键实测指标 |
| :--- | :--- | :---: | :--- |
| 1. `tests/test_sim2real_deployment.py` (`TC-01~TC-12`) | **零 PyTorch 强屏蔽** | **9/9 PASS** (`26.7s`) | `TC-01` Py3.8 AST `14/14 ok`; `TC-08` `695 steps, latched=True, 13.4 cm`; `TC-10` `res_tilt=0.002°, res_h=-0.0 mm`; `TC-11` 双进程 `fsm_p99=7.90 ms, loop_p99=10.60 ms, ls_age_max=17.0 ms, wd=0`; `TC-12` 9 项回归（含 mid-CRC 150ms `SIGSTOP`、30° 弯腰 LIO、`rot90` 跑道、空手防误举起）全过 |
| 2. `scripts/sim2real/orin_check.py --mode all --ddim_steps 4` | **零 PyTorch 强屏蔽** | **PASS** (`2.5s`) | `Py3.8 AST 14/14 ok`; 3 ONNX `opset=16, trt85_safe=True, forbidden=[]`; `tracker p50/p99=1.015/4.049 ms`, `gen p50/max=20.77/27.77 ms`, `loop_compute p50/p99=3.319/6.466 ms` |
| 3. `scripts/sim2real/build_g1_runner_bundle.py` | **零 PyTorch 强屏蔽** | **PASS** (`2.7s`) | `23 files | 53.44 MiB`（`TC-09` 已在源树外空 `PYTHONPATH` 独立解压实测通过） |
| 4. `tests/test_gemini335_onboard_perception.py` | 回归 | **PASS** (`54.6s`) | 多位姿 RGB+D / 杂乱场景分割 + 闭环重定位全过 |
| 5. `tests/test_v35_omni_upgrade.py` | 回归 | **PASS** (`45.7s`) | v3.5 / v3.5b C2 朝向与向后兼容全过 |
| 6. `tests/test_mujoco_sim2sim.py` | 回归 | **PASS** (`29.8s`) | 8/8 MuJoCo Sim2Sim 物理同构测试全过 |

#### (b) 双进程 `--no_stl` 端到端全场景验收（`virtual_g1_sim_bridge.py --no_stl` ↔ 原版 `deploy_g1_onboard.py`）

| 场景 (`--no_stl`) | 终态序列 | 落点误差 / C2 朝向误差 | 障碍数 / 碰撞帧 | FSM `p50 / p99` | Loop `p50 / p99 (max)` | `TX WD / Fail` | 踝抖动 | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S1_nostl_straight`** | `... -> CARRY_ACTIVE -> SAFE_STAND`（放箱后 **1.0s** 起身） | `12.1 cm` / `8.6°` | `0 / 0` | `2.71 / 5.52 ms` | `4.81 / 10.00 (18.72) ms` | `0 / 0` | `< 0.35°` | **PASS** |
| **`S2_nostl_rot90`** | `... -> CARRY_ACTIVE -> SAFE_STAND`（90° 跑道对齐） | `7.7 cm` / **`6.5°`** | `0 / 0` | `2.75 / 5.58 ms` | `4.77 / 10.14 ms` | `0 / 0` | `0.305°` | **PASS** |
| **`S3_nostl_040kg`** | `... -> CARRY_ACTIVE -> SAFE_STAND` | 达标 / **`0.2°`** | `0 / 0` | `2.81 / 5.65 ms` | `5.07 / 10.72 (17.25) ms` | `0 / 0` | `0.270°` | **PASS** |
| **`S4_nostl_clutter`** | `... -> CARRY_ACTIVE -> SAFE_STAND`（4 实心障碍零碰撞） | `15.0 cm`（min `1.9 cm`） / **`2.5°`** | **`4 / 0`** | `3.32 / 7.72 ms` | `5.66 / 12.39 ms` | `0 / 0` | `0.303°` | **PASS** |

### 8.4 Round 4 远程主机（真实 `unitree_sdk2py 1.0.1` + `cyclonedds 0.10.2`）精简复测清单

> 请远程测试主机在**插电高性能模式**下拉取最新 `origin/v2-speed-opt`，重点复测本轮 5 项修复在真实 CycloneDDS + 4 核 CPU 环境下的收口表现，并将结果追加到本文件 Section 9（**严禁改动 Section 1~8 原文**）：

| 编号 | 复测项 | 核心验收指标 | 预期状态 |
| :--- | :--- | :--- | :--- |
| **R4-0** | 零 PyTorch 离线门禁 (`TC-01~TC-12` + `orin_check.py --mode all`) | `9/9 PASS`（含新增 `TC-12` mid-CRC / 30° 弯腰 / `rot90` / 防误举起），`Py3.8 AST 14/14 ok` | 必测 |
| **R4-1** | **S5 `SIGSTOP/SIGCONT` 10 次连续压测**（真实 CycloneDDS 抓包统计） | 恢复后**发送侧与接收侧均 0 包 `kp>0` 漏出**（`0/10` 复发），且 `summary_json` 中 `rx_watchdog_latched` 正确记录 | 必测（F1 收口） |
| **R4-2** | **S1 `straight` 3~5 次连续跑**（含 `Loop p99` 与放箱起身时长） | 每次均迅速放箱起身进入 `SAFE_STAND`（消除 100s+ 蹲守），`Loop p99 < 20 ms`（验证多进程视觉消除 GIL 抢占），`TX WD = 0` | 必测（F2+F3 收口） |
| **R4-3** | **S2 `rot90` + `(+1.30°, +5.52°)` 倾角注入 + `c` 键标定**（2 次） | 异步标定零卡顿进入 `SAFE_STAND`，且 **`c2_err < 15°`**（对比 Round 3 `32.6°/68.3°`），`final_err < 15 cm` | 必测（F4 收口） |
| **R4-4** | **S4 `rot90_clutter` (`--enable_avoidance --clutter --move_xy 1.0 -0.6`)**（2 次） | **`Confirmed World Obstacles = 4`**（消除 `obs=9` 幻影），零/极低 `clutter_contacts`，完成抱起—避障—对齐放箱直达 `SAFE_STAND` | 必测（F5 收口） |
| **实机/Orin** | `R1~R6`、`B1~B3`、Jetson Orin NX `trtexec` FP16 引擎编译 | 仍为 **`PENDING_REAL`**（无真机/Orin 时不要编造数据） | `PENDING_REAL` |

---

## 9. Round 4 远程精简复测（2026-12-27，北京时间）

**发送侧零漏包验收失败。** 在 [`af5a7ad`](https://github.com/yzm671/sugar-fusion/commit/af5a7ad71e277377375f414ac92fc2c06c8d0414) 上，10 次暂停中有 1 次在 `SIGCONT` 后发出了旧位置指令。虚拟桥已锁存，旧包仍到达了回环接口。建议在继续上机前解决发送中断后的旧指令问题，并保持接收侧联锁。

| 8.4 项目 | 判定 | 关键证据 |
| :--- | :--- | :--- |
| R4-0 离线 | **PASS** | 无 PyTorch，套件 9/9。`orin_check` 通过，Loop p99 6.529 ms。 |
| R4-1 S5 | **FAIL** | 发送与回环入站各检出同一条非零 `kp` 首包。恢复前锁存 10/10，未发现旧包通过接收联锁。 |
| R4-2 S1 | **FAIL**（未全数完成） | 整场 Loop p99 达标 5/5，TX WD 均为 0。4 次放箱起身，1 次在举箱时横滚超限。 |
| R4-3 S2 | **FAIL**（落点 1/2） | 2/2 锁定放箱且 C2 < 15°，第二次距目标 25.79 cm。首轮须重按 `c`。 |
| R4-4 S4 | **FAIL** | 两次搬运期间确认数恒为 4。接触子步 29 / 0，0/2 完成放箱站立。 |
| PC2 实机 R1～R6、B1～B3 与 Orin NX `trtexec` FP16 | `PENDING_REAL` | 未连接实机，未编译 Jetson 引擎。 |

**测试条件。** WSL2 Ubuntu 22.04.5，i5-10210U（4 核 8 线程，默认调度），Python 3.10.12，MuJoCo 3.5.0，ONNX Runtime 1.22.0 CPU，Mesa llvmpipe。Windows 传统高性能方案被厂商电源管理切回平衡，测试前改用交流电“最佳性能”模式。每 5 s 读取系统实际和生效模式，测试时段 186 次采样均为接电、最高性能档。结束后恢复原配置。

在干净克隆与独立虚拟环境中执行，`find_spec('torch') is None`。不继承系统/用户包，源码保持原样，未手动生成资产，未使用外部 DDS 适配脚本。19 组仿真均同步并进入 `CARRY_ACTIVE`，使用内置 `box_spec.json`、`--no_stl`、无窗口、噪声 1.0、动作延迟 12 ms、DDIM 4。真实 `unitree_sdk2py 1.0.1 + cyclonedds 0.10.2`，仿真 `--transport dds`、主控 `--lowlevel_transport dds --camera_source shm`，双方 `--dds_domain_id 1 --dds_interface lo`，每组仅有回环接口。确认视觉检测与渲染各有独立子进程。仿真 OMP / MKL / OpenBLAS / llvmpipe 各 1 线程。

**复核方法。** 每组以 `analyze_run_npz.py <run.npz> --sim_truth <summary_json>` 生成诊断表和 `--json` 指标。25,137 步数值字段均有限，独立重算 p99 一致。19 组共 38 份分析输出重跑后逐字节一致。

### 9.1 R4-0 零 PyTorch 离线门禁

按交接文档将 OMP、MKL 设为 2 线程，各执行一次，退出码均为 0。

- `python -u tests/test_sim2real_deployment.py` 通过 9/9（22.598 s，无跳过）。TC-08 共 723 步，放箱锁定，误差 7.9 cm。TC-09 源树外自检通过。TC-11 内置 UDP 双进程 325 步，FSM / Loop p99 为 14.26 / 17.43 ms，TX WD 0。TC-12 含 [CRC 内 150 ms 停顿](../tests/test_sim2real_deployment.py#L806)、弯腰 30° FK、`rot90` 进近引导与空手防误举起。
- `python -u scripts/sim2real/orin_check.py --mode all --ddim_steps 4` 通过。Py3.8 AST 14/14，3 个 ONNX 均为 `opset=16, trt85_safe=True, forbidden=[]`。Tracker p50 / p99 为 1.206 / 2.323 ms，Generator p50 / max 为 18.02 / 21.26 ms，A* p50 为 2.526 ms，Loop p50 / p99 为 4.514 / 6.529 ms。

### 9.2 R4-1 S5 暂停恢复双向抓包

连续启动 10 组 `straight`，在 `CARRY_ACTIVE` 开始后 700～749 ms 错开相位，向主控发送 `SIGSTOP`，约 1.2 s 后 `SIGCONT`，恢复后持续抓取至退出（约 5 s）。出站只读记录 Linux `PACKET_OUTGOING`，入站用 `tcpdump -Q in`。两侧各捕获 69,732 个 RTPS 数据报，载荷及重复次数完全匹配，抓包内核丢包为 0。按写者及序号配对 10,202 条 `LowCmd`，逐包验证 SDK CRC 及 29 关节增益，无缺号或重复。

以发送 `SIGCONT` 前的时间戳为零点。TX / RX 表示同一包的回环出站 / 入站。表中非零计数为恢复后 `kp>0` 的包数，锁存及拒收列取自 `summary_json` 的 `rx_watchdog_latched` 和 `rx_rejected_stale_kp_cmds`。

| S5 | 停顿 ms | 暂停时 TX 位置 | TX WD | 恢复后包数 | 首包序号 · TX / RX ms | 非零 TX / RX | 锁存 / 拒收 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | 1200.888 | 等待下一拍 | 0 | 505 | 494 · 2.433 / 2.487 | 0 / 0 | true / 0 |
| 02 | 1200.603 | 序列化 | 1 | 505 | 543 · 18.436 / 18.494 | 1 / 1 | true / 0 |
| 03 | 1200.613 | 等待下一拍 | 2 | 506 | 504 · 3.865 / 3.916 | 0 / 0 | true / 0 |
| 04 | 1200.618 | 等待下一拍 | 0 | 505 | 600 · 11.074 / 11.117 | 0 / 0 | true / 0 |
| 05 | 1200.829 | 等待下一拍 | 0 | 505 | 502 · 7.503 / 7.543 | 0 / 0 | true / 0 |
| 06 | 1200.206 | 等待下一拍 | 2 | 505 | 499 · 6.893 / 6.947 | 0 / 0 | true / 0 |
| 07 | 1200.623 | 等待下一拍 | 0 | 505 | 502 · 6.029 / 6.087 | 0 / 0 | true / 0 |
| 08 | 1200.647 | 等待下一拍 | 2 | 505 | 506 · 7.484 / 7.524 | 0 / 0 | true / 0 |
| 09 | 1200.736 | CRC | 2 | 506 | 504 · 1.477 / 1.517 | 0 / 0 | true / 0 |
| 10 | 1201.153 | 等待下一拍 | 0 | 505 | 506 · 7.391 / 7.440 | 0 / 0 | true / 0 |

10 次均进入 `DAMPING_FAULT`，其中 5 次记录 `lowcmd_watchdog_latched`，5 次记录 `control_loop_stall`。后者由主循环检测停顿，TX WD 可以为 0。

**第 02 次的异常首包。** `#543` 的 RTPS 源时间为恢复后 18.362 ms，29 个关节 `kp` 均非零，最大 99.0984。其 29 个位置指令与暂停前 `run.npz` 第 270 帧的 `q_cmd_sdk` 完全相同（索引从 0 起，该帧时间早于恢复 1,219.825 ms）。`#544` 于 +20.911 ms 到达，已是 `kp=0, kd=8.0`。10 次恢复的 5,052 条命令中，除 `#543` 外的 5,051 条均为全关节阻尼。

**发送顺序。** 只读线程栈显示第 09 次暂停于 CRC，恢复首包为阻尼。第 02 次已通过[写前时效复检](../scripts/sim2real/deploy_g1_onboard.py#L1226)，停在 `Write → cyclonedds/pub.py:183 → serialize`。序列化位于复检和实际发送之间，恢复后仍能写出旧命令。建议将此暂停位置单独加入 TC-12。

**接收侧。** 每次暂停期间对虚拟桥只读采样，10 次均在恢复前看到 `hoist_active=false` 且 `rx_watchdog_latched=true`。按[接收联锁](../scripts/sim2real/virtual_g1_sim_bridge.py#L673)，超时清空队列，锁存后取到的正增益命令会被阻尼替代。第 02 次 `LowState #4063 / #4064` 入站间隔内（+18.257～25.880 ms）先后到达 `#543～545`。桥[只取最新有效样本](../scripts/sim2real/deploy_g1_onboard.py#L924)，旧包可能在应用取样前已被覆盖。这与拒收计数 0 相符。**网络入站有 1 条，按锁存状态和代码推断通过联锁为 0 条**。未逐物理步记录执行器增益，无法把这一推断当作执行器实测。

### 9.3 R4-2～R4-4 原生 DDS 搬运结果

9 次均按 `PRE_HANGING → GROUND_VERIFY → SEARCH_AND_STAND → CARRY_ACTIVE` 启动，TX WD 和写失败均为 0。下表以分析器的全程 p99 验收，另列仅取 `CARRY_ACTIVE` 帧重算的 Loop p99。XY / C2 均为仿真真值。出现 `Placement latched -> SAFE_STAND` 后继续观察 2.5 s，先请求仿真桥保存终值，再按 `o` 收尾，避免退出阻尼改变箱体落点。未完成时的终值仅供定位。

| 会话 | 步数 | FSM p99 ms | Loop p99 / max ms | 搬运 Loop p99 ms | ≥20 ms 步数 | 最高箱心 m | 末帧 XY cm / C2 ° | 放箱锁定时间或退出原因 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S1-01 | 1092 | 15.057 | 19.942 / 45.383 | 21.660 | 10 | 0.705 | 10.00 / 4.85 | `SAFE_STAND` 19.40 s |
| S1-02 | 1124 | 8.871 | 17.032 / 48.544 | 17.862 | 6 | 0.722 | 19.76 / 6.27 | `SAFE_STAND` 19.99 s |
| S1-03 | 492 | 6.357 | 10.528 / 13.409 | 10.931 | 0 | 0.308 | 25.18 / 31.14 | `roll_exceeded(-45.8deg)` |
| S1-04 | 1049 | 11.633 | 18.716 / 46.163 | 22.170 | 9 | 0.713 | 7.13 / 5.15 | `SAFE_STAND` 18.50 s |
| S1-05 | 1051 | 7.918 | 13.965 / 17.655 | 14.804 | 0 | 0.723 | 10.37 / 6.56 | `SAFE_STAND` 18.48 s |
| S2-01 | 3869 | 16.849 | 27.299 / 48.107 | 24.131 | 153 | 0.722 | 11.07 / 6.39 | `SAFE_STAND` 75.74 s |
| S2-02 | 2344 | 14.690 | 22.272 / 46.174 | 22.599 | 37 | 0.723 | 25.79 / 4.79 | `SAFE_STAND` 44.56 s |
| S4-01 | 3300 | 18.368 | 29.831 / 63.353 | 30.315 | 126 | 0.672 | 90.06 / 21.29 | `roll_exceeded(-45.9deg)` |
| S4-02 | 8226 | 11.292 | 18.925 / 50.952 | 21.615 | 62 | 0.140 | 116.62 / 90.00 | 回到搜索，165 s 按 `o` |

**S1 直行 0.90 m。** 5 次整场 Loop p99 均 < 20 ms，仍有 25 / 4,808 步达到或超过 20 ms。仅看搬运段，01、04 的 p99 仍超预算。03 在控制开始后 9.82 s 横滚 −45.8°，最高箱心仅 0.308 m，未完成举箱。其余 4 次均在约 20 s 内锁定放箱，未见 100 s 以上蹲守。

| S1 | 放箱时刻 s | 放箱至起身 s（墙钟 / 仿真） | 放箱至 SAFE_STAND s（墙钟） |
| :--- | :--- | :--- | :--- |
| S1-01 | 16.924 | 1.870 / 1.80 | 2.477 |
| S1-02 | 17.570 | 1.829 / 1.75 | 2.422 |
| S1-04 | 16.010 | 1.935 / 1.80 | 2.494 |
| S1-05 | 15.931 | 1.914 / 1.75 | 2.549 |

以下阈值仅用于计时。只读采集桥送给[渲染进程的位姿](../scripts/sim2real/virtual_g1_sim_bridge.py#L737)，每 25 个物理步一帧（20 Hz 仿真时间）。举箱超过 0.50 m 后，箱心回落至 ≤ 0.16 m 并维持 5 帧，首帧记作放箱。随后骨盆 ≥ 0.70 m 且箱心仍落地连续 7 帧，首帧记作起身。时刻从首个 NPZ 时间戳起算，采样间隔为 0.05 s 仿真时间。若把站高改为 0.72 m，4 次墙钟用时为 1.97～2.05 s。

**S2 转向与标定。** `rot90 --calib_err_rpy_deg 1.30 5.52 0.0`。首轮第一次按 `c` 返回 `Ground calibration failed (tilt=999.00deg)`，停留在 `GROUND_VERIFY`。约 38.27 s 后在同一会话重按成功，等待重按的时间计入全程。第二轮一次成功。两次成功均输出 `Calibrated` 和 `[READY]`，结束后均已删除 `gemini335_calib.yaml`。

| 会话 · 第几次按 c | 结果 | 内点 | 残差 ° / mm | 按键至结果 ms | 窗口 Loop 最大 ms | ≥20 ms 步数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S2-01 · 1 | 失败 | — | — | 36.67 | 10.419 | 0 |
| S2-01 · 2 | 成功 | 3757 | 0.1581 / +5.55 | 163.38 | 31.334 | 2 |
| S2-02 · 1 | 成功 | 3913 | 0.2934 / +7.62 | 126.84 | 26.831 | 1 |

窗口从按键前一帧取到结果输出后的第一帧。标定期间主循环持续更新，未触发 TX WD，两次成功窗口均有超过 20 ms 的步，不能认定零超时。两次 C2 均 < 15°，仅 01 的 XY < 15 cm。02 在锁定附近已偏 25.79 cm，[放箱条件](../scripts/sim2real/policy_runtime.py#L1175)使用[默认 0.55 m](../scripts/sim2real/policy_runtime.py#L345)的估计距离门槛，因此进入 `SAFE_STAND` 仍需单独核对落点。

**S4 杂物避障。** `--preset rot90 --clutter` 实际选择 `rot90_clutter`，目标净距 0.162 m。主控 `--move_xy 1.0 -0.6 --enable_avoidance`。两次分别在 2.86 / 2.88 s 将 `Confirmed World Obstacles` 从 0 更新为 4，此后一直为 4，覆盖搬运段 3,049/3,049 和 381/381 帧。

- **S4-01** 曾抬箱至 0.672 m。仿真第 45 s 箱心已落至 0.140 m，距目标仍有 114.1 cm，主控 `contact_intent≈1`。第 56～57 s 杂物接触子步累计由 0 增至 29，随后横滚 −45.9° 退出。接触计数无法区分所碰物体。
- **S4-02** 第 12.89 s 报 [`Box lost (12 frames)`](../scripts/sim2real/deploy_g1_onboard.py#L1875) 后回到 `SEARCH_AND_STAND`。同步后观察至 165 s 仍未重新抓箱。箱心 XY 始终为 (1.30, 0.45) m，零接触不能判为绕行成功。

S1-03 和 S4-01 故障退出时，桥端最终 `rx_watchdog_latched=true`，其余 7 次搬运为 `false`。这两次主控先结束，桥端只保存最终锁存位，不能据此判定接收超时先于横滚故障。

---

## 10. Round 5 开发机审核、精准根因修复与本地验收（2026-12-27）

> 对应审核对象：远程 Ubuntu 22.04 WSL2（`i5-10210U` 4 核、插电最佳性能、真实 `unitree_sdk2py 1.0.1` + `cyclonedds 0.10.2`、零 PyTorch、`--no_stl --noise_scale 1.0 --action_delay_ms 12.0`）在 `commit d3b2232` 提交的 Section 9（Round 4，19 组原生 DDS 双进程实测 + 双向抓包 + 线程栈追踪）。

### 10.1 Round 4 已确认收口的进展

- **`R4-0` 零 PyTorch 离线门禁**：`9/9 PASS`（`22.6s`），`orin_check` `Loop p99 = 6.529 ms`，`Py3.8 AST 14/14`。
- **F2 腰部 FK LIO 合成**：S1 4/4 完成局均在放箱后 **`1.75 ~ 1.80 s`** 仿真时间站起、`18.48 ~ 19.99 s` 锁定 `SAFE_STAND`，彻底告别 100 s+ 蹲守。
- **F3 多进程 SHM 视觉**：S1 整场 `Loop p99 < 20 ms` 达 **`5/5`**，`TX WD = 0` 达 **`9/9`**（全部搬运局零看门狗触发）。
- **F4 `rot90` 朝向跑道引导**：S2 `2/2` 锁定 `SAFE_STAND` 且 **`c2_err = 6.39° / 4.79°`**（`< 15°`，较 Round 3 `32.6°/68.3°` 大幅收敛）。
- **F1 发送前门禁 + 接收侧联锁**：S5 第 09 次停在 `CRC()` 内已 0 漏包；接收侧 `10/10` 在 `SIGCONT` 前即完成 `rx_watchdog_latched=true` 锁存。

### 10.2 Round 4 剩余 5 项根因定位与 Round 5 修复清单

| 编号 | Round 4 远程实测现象（Section 9） | 精准根因 | Round 5 修复内容（已合入代码） |
| :--- | :--- | :--- | :--- |
| **F5-1** | **S5 第 02 次 `1/10` 恢复后发出 1 包陈旧 `kp=99.1`**（线程栈锁定在 `Write → cyclonedds/pub.py:183 → serialize`），且接收侧无法直接以物理步实测证明执行器零漏出 | `cyclonedds/pub.py:183` 在 `Write(cmd)` 内执行纯 Python `sample.serialize(...)`（耗时 `~1.0~1.5 ms`，占 10 ms TX 周期的 `~10%`），落在原 Gate 1 之后、`ddspy_write` 之前；同时仿真桥侧 `KeepLast(1)` 覆盖会掩盖拒收计数且未逐物理步记录执行器增益。 | 1. **`deploy_g1_onboard.py` (`UnitreeG1LowLevelBridge`)**：在首包学习 `serialize` 参数签名后，后续包于 **`Write(cmd)` 之外预序列化**；并在 `cmd.serialize()` 上挂接 **Gate 2 写前二次时效复检**——若 `SIGSTOP` 命中 `serialize()` 内或刚进 `Write()`，在进入 C 层 `ddspy_write` 前最后微秒当场丢弃陈旧字节流、替换为纯 `kp=0, kd=8.0` 阻尼序列化载荷并永久锁存（未保护窗口从 `~1,200 µs` 压缩 ~240× 至 `~5 µs`）。<br>2. **`virtual_g1_sim_bridge.py`**：改为 `poll_lowcmd_all()` 排空本拍全部到达样本统计 `rx_rejected_stale_kp_cmds`，并新增逐 500 Hz 物理步实测字段 **`rx_post_latch_applied_nonzero_kp_steps`** 与锁存时刻 **`rx_watchdog_latch_sim_t`**（便于区分故障前/主控退出后锁存）。<br>3. **`TC-12`（6c）**：新增在 `cmd.serialize(use_version_2=True)` 内注入 150 ms `SIGSTOP` 及预序列化快速路径双回归单测。 |
| **F5-2** | **4 核 CPU 下 `S2 / S4` `Loop p99 = 22.3 ~ 29.8 ms`**、`S1-01/04` 搬运段 `Loop p99 = 21.7 ~ 22.2 ms`、`S2-01` 出现 153 步 `≥ 20 ms` | 1. `OnnxTrackerBackend` / `OnnxGeneratorBackend` 默认 `intra_threads=2` 且未关闭 ORT 线程自旋等待（`allow_spinning=1`），在 4 核 CPU 上与 500 Hz 仿真 + Mesa 渲染 + SHM 视觉抢核（实测 `intra=1, spin=0` 反而把 Generator `max` 从 `41.57 ms` 降到 `17.50 ms`，快 2.4×！）；<br>2. `GROUND_VERIFY` 下 SHM 视觉仍高频跑地面 RANSAC；<br>3. `deploy_g1_onboard.py` 未设默认单线程 `OMP/MKL/OPENBLAS`。 | 1. **`policy_runtime.py`**：Tracker 与 Generator 均切为 **`intra_threads=1` + 关闭 `intra_op/inter_op.allow_spinning="0"`**。<br>2. **`deploy_g1_onboard.py`**：默认 `setdefault("OMP/MKL/OPENBLAS_NUM_THREADS", "1")`；SHM 视觉子进程按状态降频（`ground` 5 Hz、`BLIND_FK_LOCK` 休眠 `idle` 释放整颗核心、`detect` ~18 Hz）。本地带噪 12 ms 延迟 `S1/S2` `Loop max` 压至 **`13.86 ~ 15.23 ms`**（全程 `0` 帧超 20 ms！）。 |
| **F5-3** | **S2-01 首次按 `c` 失败（`tilt=999.00deg`, `36.67 ms`）**，重按才成功；S2-02 放箱偏 `25.79 cm` | 1. `calibrate_gemini335_from_ground_plane()` 候选地面带仅 `|z - z_floor| < 0.12 m`，在 `+5.52°` 支架倾角叠加站立微晃（`~7°`）时把 `1.0~2.0 m` 处地面点向下推出 `-0.12 m` 以外导致候选点 `< 80` 直接报 `999°`；<br>2. `SEARCH_AND_STAND` 结束时用单帧带噪 `cur_xy_w` 而非 1.5 s EMA 平滑的 `_settle_ref_xy` 锚定相对目标。 | 1. **`depth_box_perception.py`**：紧带点 `< 350` 时自动启用非对称宽带 `[z_floor - 0.34, z_floor + 0.16] m`（保留对 0.28 m 纸箱顶面的排斥，覆盖 `±10°` 倾角），并放宽法向阈值至 `0.82`；**`deploy_g1_onboard.py`** `calibrate_ground()` 增加 3 帧瞬态重试；**`TC-12`（10）**新增 `(+1.5°, +7.5°)` 大倾角首按恢复单测。<br>2. **`deploy_g1_onboard.py`**：`SEARCH_AND_STAND` 改用 1.5 s 平滑 `_settle_ref_xy` 锚定目标。 |
| **F5-4** | **S4-02 12.89 s 报 `Box lost (12 frames)` 后退回 `SEARCH_AND_STAND` 永久卡死 150 s** | 绕障切换原生抓取瞬间 `_nav_path_w` 置空但 `table_leg_c` 仍遮挡视线 0.6 s，触发 12 帧丢箱退回搜索；此时机器人已转头背离箱体，静止搜索永远看不到箱子。 | **`deploy_g1_onboard.py`**：Stage B（已确认障碍非空）在未完成直行锁存或障碍遮挡视线（`min_chord_gap_2d < 0.30 m`）时屏蔽丢箱中断，并将非遮挡丢箱门槛提至 `120` 帧（Stage A 无障碍保持 `12` 帧不变）。 |
| **F5-5** | **S4 带噪 12 ms 下同步 A* 尖峰（最坏 `43~101 ms`）、北侧抱箱误选被夹 C2 分支与侧躺箱未锁存** | 1. A* 失败路径缺少全局冷却且单次展开高达 `3200×2` 节点；<br>2. `_c2_branch_obs_pen` 未惩罚穿过 `blue_crate` 的箱-目标连线；<br>3. 带噪转向帧把箱体拆成重复障碍；<br>4. 侧躺放箱（`0.170 m`）+ 深度噪声超出 `rest_obj_z + 0.04 = 0.18 m` 及冗余原始 C2 门控导致站稳未锁存。 | 1. **`obstacle_planner.py` + `policy_runtime.py`**：A* 加入硬墙钟预算 `max_time_ms`（空手 `3.5 ms` / 搬运 `4.0 ms`、`max_expansions=1200`、`res=0.10`）及全路径 25 步冷却；`_c2_branch_obs_pen` 增加连线弦隙惩罚；`settle_latch` 对齐 `policy_runner.py` 去掉原始 C2 门控并容忍 `0.17 m` 侧躺箱（`+0.06 m`）。<br>2. **`deploy_g1_onboard.py`**：持箱期及 `SAFE_STAND` 冻结障碍摄入、半径自适应合并 `max(0.45, r1+r2+0.14)`、转向角速度门槛收紧至 `0.18 rad/s`。 |

### 10.3 Round 5 本地开发机全量验收数据（Windows 11, CPU ONNX, `--no_stl`）

#### (a) 6/6 全量自动化测试套件（Suite 1~3 经 `sitecustomize.py` 严格屏蔽 `torch / sugar_rl / sugar_il`）

| 套件 | 模式 | 结果 | 关键实测指标 |
| :--- | :--- | :---: | :--- |
| 1. `tests/test_sim2real_deployment.py` (`TC-01~TC-12`) | **零 PyTorch 强屏蔽** | **9/9 PASS** (`28.4s`) | `TC-01` Py3.8 AST `14/14 ok`; `TC-08` `695 steps, latched=True, 13.4 cm`; `TC-11` 双进程 `fsm_p99=8.93 ms, loop_p99=12.74 ms, ls_age_max=14.8 ms, wd=0`; `TC-12` 全 10 项回归（含新增 `cmd.serialize()` 内 150 ms `SIGSTOP`、预序列化缓存与 `(+1.5°, +7.5°)` 大倾角首按标定）全过 |
| 2. `scripts/sim2real/orin_check.py --mode all --ddim_steps 4` | **零 PyTorch 强屏蔽** | **PASS** (`2.4s`) | `Py3.8 AST 14/14 ok`; 3 ONNX `opset=16, trt85_safe=True, forbidden=[]`; **`tracker p50/p99 = 1.012 / 1.708 ms`**（较 Round 4 `4.049 ms` 降 >55%），**`gen p50/max = 16.01 / 18.20 ms`**，**`loop_compute p50/p99 = 2.716 / 3.882 ms`** |
| 3. `scripts/sim2real/build_g1_runner_bundle.py` | **零 PyTorch 强屏蔽** | **PASS** (`2.7s`) | `23 files | 53.44 MiB`（`TC-09` 源树外零 PyTorch 独立解压实测通过） |
| 4. `tests/test_gemini335_onboard_perception.py` | 回归 | **PASS** (`72.6s`) | 全项通过 |
| 5. `tests/test_v35_omni_upgrade.py` | 回归 | **PASS** (`~46s`) | 全项通过 |
| 6. `tests/test_mujoco_sim2sim.py` | 回归 | **PASS** (`33.5s`) | 8/8 全项通过 |

#### (b) 与远程同条件（`--no_stl --noise_scale 1.0 --action_delay_ms 12.0`，且不手设 `OMP_NUM_THREADS`）双进程实测

| 场景 | 终态 | 落点误差 / C2 朝向 | 障碍 / 碰撞 | FSM `p50 / p99 (max)` | Loop `p50 / p99 (max)` | `TX WD` | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`S1_noisy12ms`** | `SAFE_STAND` | `9.1 cm` / `12.3°` | `0 / 0` | `4.38 / 7.63 (10.93) ms` | `7.07 / 12.66 (15.23) ms` | `0 / 0` | **全程 0 帧 `≥ 20 ms`** |
| **`S2_rot90_noisy12ms`** | `SAFE_STAND` | `10.5 cm` / **`0.3°`** | `0 / 0` | `4.84 / 7.92 (9.61) ms` | `7.99 / 12.85 (13.86) ms` | `0 / 0` | **全程 0 帧 `≥ 20 ms`** |
| **`S4_noisy12ms`（多组对比）** | 见备注 | `10.1~25.3 cm` / `0.5°~1.4°` | `4 / 0`（成功局） | `5.04 / 9.42 (25.06) ms` | `8.04 / 14.11 (29.53) ms` | `0 / 0` | 改用 A* 墙钟上限 + 单线程无自旋后 `FSM p99` 稳定 `< 10.5 ms`、`Loop p99` `< 15.8 ms`、`TX WD = 0`；带 1.0× 深度噪 + 12 ms 延迟的 `rot90_clutter` 仍存在随机绕障方差（已补 `0.18 rad/s` 转向运动模糊门限抑制重复建图，请远程在原生 DDS 下核实通过率） |

### 10.4 Round 5 远程主机精简复测清单（请追加至 Section 11，勿改动 Section 1~10）

| 编号 | 复测项 | 核心验收指标 | 状态 |
| :--- | :--- | :--- | :--- |
| **R5-0** | 零 PyTorch 离线门禁 (`TC-01~TC-12` + `orin_check.py --mode all`) | `9/9 PASS`（含 `TC-12` 6c `serialize()` 停顿与 10 大倾角首按标定），核对单线程无自旋后 `orin_check` 的 `tracker / generator / loop p99` | 必测 |
| **R5-1** | **S5 `SIGSTOP/SIGCONT` 连续 10 次双向抓包**（含特意覆盖序列化窗口） | 目标：**发送侧与回环入站均 `0/10` 漏出 `kp>0`**；同时核对 `summary_json` 新增的逐物理步实测 **`rx_post_latch_applied_nonzero_kp_steps == 0`** 与 `rx_watchdog_latch_sim_t` | 必测（F5-1 收口） |
| **R5-2** | **S1 `straight`（3~5 次）** | 核对搬运段 `Loop p99 < 20 ms`（验证 `intra=1, spin=0` 消除 4 核抢核）、`≥20 ms` 步数大幅下降、完成率与 `TX WD = 0` | 必测（F5-2 收口） |
| **R5-3** | **S2 `rot90` + `(+1.30°, +5.52°)` 倾角 + `c` 键标定（2~3 次）** | 核对 **首次按 `c` 一次成功**（消除 `tilt=999°`）、标定窗口与全程 `Loop p99 < 20 ms`、`c2_err < 15°` 与落点精度 | 必测（F5-2+F5-3 收口） |
| **R5-4** | **S4 `rot90_clutter` (`--enable_avoidance --clutter --move_xy 1.0 -0.6`)（2~3 次）** | 核对无 `Box lost` 永久卡死、`Confirmed World Obstacles == 4`、搬运段 `Loop p99 < 20 ms`、`TX WD = 0` 及完成至 `SAFE_STAND` 的成功率与碰撞子步 | 必测（F5-4+F5-5 收口） |
| **实机/Orin** | `R1~R6`、`B1~B3`、Jetson Orin NX `trtexec` FP16 引擎编译 | 保持 **`PENDING_REAL`** | `PENDING_REAL` |

---

## 11. Round 5 远程精简复测（2026-12-27，北京时间）

**S5 本轮未复现非零增益漏包。** 11 次搬运有 10 次完成放箱并站立。主要未达标项为搬运段延迟、S2 放箱精度和 S4 第 02 次举箱时的横滚故障。

| 10.4 项目 | 判定 | 实测摘要 |
| :--- | :--- | :--- |
| R5-0 离线 | **PASS** | 套件 9/9，自检通过。主控默认单线程补测 Loop p99 6.334 ms。 |
| R5-1 S5 | **PASS** | 10 次恢复后的出站和入站均未见 `kp>0`，锁存后非零增益物理步为 0。 |
| R5-2 S1 | **FAIL** | 5/5 放箱站立。搬运段 Loop p99 仅 2/5 低于 20 ms，74 步 ≥20 ms。 |
| R5-3 S2 | **FAIL** | 首按标定和放箱站立均 3/3。全程 Loop p99 达标 1/3，C2 < 15° 达标 2/3。 |
| R5-4 S4 | **FAIL** | 障碍数 4，零杂物接触，无丢箱回退。2/3 放箱站立，搬运段 Loop p99 达标 0/3。 |
| 实机 R1～R6、B1～B3 与 Jetson Orin NX `trtexec` FP16 | `PENDING_REAL` | 未连接实机，未编译引擎。 |

**环境与执行。** 测试版本 [`97e4634`](https://github.com/yzm671/sugar-fusion/commit/97e4634681eb657f1399eeeccd40ac80fc090071)。i5-10210U（4 核 8 线程），WSL2 Ubuntu 22.04.5，Python 3.10.12，MuJoCo 3.5.0，ONNX Runtime 1.22.0 CPU。Windows 接电“最佳性能”，每 5 s 核对实际与生效模式，覆盖测试前后的 179 次采样全部符合，结束后恢复原配置。独立虚拟环境不继承系统或用户包，`find_spec('torch') is None`。干净克隆，使用仓库 `box_spec.json`，未生成额外模型资产，未使用外部 DDS 适配脚本。

按清单顺序串行运行 21 组无窗口仿真，`unitree_sdk2py 1.0.1 + cyclonedds 0.10.2`。仿真 `--transport dds --no_stl --noise_scale 1.0 --action_delay_ms 12.0`，主控 `--lowlevel_transport dds --camera_source shm --ddim_steps 4`。两端均用 `--dds_domain_id 1 --dds_interface lo`，每组网络命名空间仅启用回环。OMP、MKL、OpenBLAS、llvmpipe 各 1 线程，默认 CPU 调度。渲染与 SHM 检测各有独立子进程。

**数据复核。** 每组执行 `analyze_run_npz.py <run.npz> --sim_truth <summary_json>` 和 `--json`。22,631 步数值字段均有限，全程 p99 独立重算一致，42 份分析输出重跑后逐字节一致。

### 11.1 R5-0 离线门禁与线程配置

按交接文档设置 `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`，原命令各执行一次，均以 0 退出。

- `python -u tests/test_sim2real_deployment.py` 通过 **9/9**（21.755 s，无跳过）。TC-08 运行 723 步，锁定放箱，误差 7.9 cm。TC-09 独立包自检通过。TC-11 内置 UDP 双进程 325 步，FSM / Loop p99 为 7.28 / 10.68 ms，TX WD 0。
- TC-12 通过，包括 [6c 的 150 ms 序列化内停顿与预序列化缓存路径](../tests/test_sim2real_deployment.py#L855)、[第 10 项大倾角 (+1.50°, +7.50°) 标定](../tests/test_sim2real_deployment.py#L1011)。6c 用 `sleep` 模拟停顿，真实进程信号见 11.2。
- `python -u scripts/sim2real/orin_check.py --mode all --ddim_steps 4` 通过。Py3.8 AST 14/14，3 个 ONNX 均为 `opset=16, trt85_safe=True, forbidden=[]`，A* p50 1.392 ms。

**原版自检仍显式指定 2 线程。** [自检构造函数调用](../scripts/sim2real/orin_check.py#L108)覆盖了[部署主控](../scripts/sim2real/deploy_g1_onboard.py#L2154)使用的[单线程默认值](../scripts/sim2real/policy_runtime.py#L92)。原版只输出 Generator p50 和 max。

| 测试口径 | Tracker p50 / p99 ms | Generator p50 / p99 / max ms | Loop p50 / p99 ms |
| :--- | :--- | :--- | :--- |
| 原版 `orin_check`，显式 2 线程 | 1.629 / 3.289 | 36.59 / 未输出 / 38.32 | 4.725 / 7.368 |
| 补测，主控默认 1 线程 | 1.356 / 2.650 | 17.395 / 23.144 / 23.262 | 4.059 / 6.334 |
| 补测，显式 2 线程 | 1.418 / 2.631 | 32.243 / 42.423 / 42.796 | 4.446 / 6.809 |

补测在源树外复用 `benchmark_runtime` 的输入、预热、随机种子 123 和计时循环，保留逐次计时。单线程组省略显式线程参数。两组均为 Tracker 100 次、Generator 100 次（原版 10 次）、Loop 60 步。直接读取 Tracker、Encoder、Denoiser 三个 ORT 会话，确认 `inter_op=1`，`intra_op` 分别为 1 / 2，两个 `allow_spinning` 均为 `0`。仅作本机 CPU 离线对照。

### 11.2 R5-1 S5 连续 10 次暂停恢复

**达到本轮零漏包目标。** 10 次均进入 `DAMPING_FAULT`。恢复后的 5,051 条 `LowCmd` 全部满足 29 关节 `kp=0, kd=8.0`。发送和回环入站各 0 条非零 `kp`，10 份 `summary_json` 的 `rx_watchdog_latched=true`、`rx_rejected_stale_kp_cmds=0`、`rx_post_latch_applied_nonzero_kp_steps=0`。

每次在 `straight` 进入 `CARRY_ACTIVE` 约 0.7 s 后，按最近 12 个出站包的节拍错开信号时机。只向主控发 `SIGSTOP` / `SIGCONT`，恢复后继续抓取约 5 s。只读 `PACKET_OUTGOING` 记录出站，`tcpdump -Q in` 记录入站。每侧 69,713 个 RTPS 数据报，载荷和出现次数一致，抓包内核丢包 0。按写者和序号配对 10,118 条 `LowCmd`，SDK CRC 全部通过，未发现缺号或重复。

首包时间相对发出 `SIGCONT` 前的时间戳。非零列按包计。锁存时间 `rx_watchdog_latch_sim_t` 从仿真启动算起，末列为锁存后[写入执行器前的逐物理步检查](../scripts/sim2real/virtual_g1_sim_bridge.py#L707)。

| S5 | 暂停 ms | 暂停时 TX 位置 | TX WD | 恢复后包数 | 首包序号 · TX / RX ms | 非零包 TX / RX | 锁存时间 s | 非零步数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | 1200.590 | CRC | 2 | 505 | 507 · 1.400 / 1.458 | 0 / 0 | 7.060 | 0 |
| 02 | 1200.565 | `ddspy_write` 调用 | 2 | 505 | 507 · 0.980 / 1.050 | 0 / 0 | 7.040 | 0 |
| 03 | 1200.816 | CRC | 2 | 505 | 507 · 2.124 / 2.179 | 0 / 0 | 6.720 | 0 |
| 04 | 1200.600 | CRC | 2 | 505 | 510 · 2.716 / 2.770 | 0 / 0 | 6.678 | 0 |
| 05 | 1200.633 | CRC | 2 | 505 | 505 · 2.099 / 2.113 | 0 / 0 | 6.678 | 0 |
| 06 | 1203.287 | CRC | 1 | 505 | 505 · 6.937 / 6.996 | 0 / 0 | 6.494 | 0 |
| 07 | 1200.651 | CRC | 2 | 506 | 508 · 2.049 / 2.104 | 0 / 0 | 6.662 | 0 |
| 08 | 1200.283 | CDR 预序列化 | 0 | 505 | 509 · 3.277 / 3.343 | 0 / 0 | 6.900 | 0 |
| 09 | 1200.626 | CRC | 2 | 505 | 511 · 1.658 / 1.693 | 0 / 0 | 6.778 | 0 |
| 10 | 1200.608 | 初始化 LowCmd | 2 | 505 | 508 · 2.425 / 2.491 | 0 / 0 | 6.620 | 0 |

- **08 命中真实预序列化。** 暂停栈为 [`_publish_once` 第 1261 行](../scripts/sim2real/deploy_g1_onboard.py#L1261) → `cyclonedds.idl.serialize` → `ensure_size`。恢复后 `#509` 已是阻尼。此轮由 `control_loop_stall(1221.5ms>120.0ms)` 触发故障，TX WD 为 0，另外 9 轮报告 `lowcmd_watchdog_latched`。此次覆盖了预序列化，无法从线程栈确定由哪一道复检先拦截。
- **02 的暂停边界。** 线程栈位于 `cyclonedds/pub.py:189`。非零 `#506` 在请求 `SIGSTOP` 后约 0.115 ms 产生源时间戳、0.130 ms 出站、0.159 ms 入站，距恢复仍约 1.2 s。恢复首包是阻尼 `#507`。该包计入暂停边界，未计入恢复后。
- **锁存时序。** 10 次在 `SIGCONT` 前均有仿真日志显示仿真时刻已超过相应锁存时刻，且指令年龄超过 150 ms。按各次 `(sim_sec − rx_watchdog_latch_sim_t) / 0.002` 合计 30,564 个锁存后物理步。计数依据为仿真桥导出的字段。10 次样本没有覆盖所有可能的线程调度。

### 11.3 R5-2～R5-4 搬运、标定与避障

11 次搬运均进入 `CARRY_ACTIVE`，**TX WD / 写失败均为 0 / 0**。完成以主控报告 `Placement latched -> SAFE_STAND` 且 NPZ 记录该状态为准。锁定后再观察 2.5 s，先请求仿真桥保存真值，再按 `o` 收尾。成功局末帧的 `DAMPING_HOLD` 来自人工结束流程。

全程取 `analyze_run_npz.py` 输出。搬运段仅选 `fsm_state == "CARRY_ACTIVE"`，以 `loop_total_ms` 重算 p99 和 ≥20 ms 步数。XY / C2 取仿真终值，未完成局仅供定位。锁定时间从首个 NPZ 时间戳算起。

| 会话 | 步数 全程 / 搬运 | 全程 FSM p99 ms | 全程 Loop p99 / max ms | 搬运 Loop p99 ms | ≥20 ms 全程 / 搬运 | XY cm / C2 ° | 放箱锁定或故障 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S1-01 | 1045 / 704 | 13.631 | 18.129 / 106.554 | 17.937 | 8 / 6 | 2.52 / 5.83 | `SAFE_STAND` 18.48 s |
| S1-02 | 1083 / 738 | 11.788 | 18.777 / 31.248 | 20.039 | 8 / 8 | 14.75 / 9.38 | `SAFE_STAND` 19.15 s |
| S1-03 | 1067 / 727 | 11.071 | 18.945 / 42.032 | 20.136 | 8 / 8 | 17.18 / 1.73 | `SAFE_STAND` 18.86 s |
| S1-04 | 1057 / 713 | 7.870 | 13.916 / 35.273 | 14.838 | 2 / 2 | 7.24 / 10.73 | `SAFE_STAND` 18.62 s |
| S1-05 | 1153 / 811 | 17.762 | 29.857 / 39.918 | 31.168 | 54 / 50 | 18.91 / 1.18 | `SAFE_STAND` 20.85 s |
| S2-01 | 1849 / 1456 | 8.093 | 13.713 / 25.806 | 13.797 | 6 / 6 | 7.99 / 0.69 | `SAFE_STAND` 34.46 s |
| S2-02 | 2553 / 2163 | 13.617 | 22.043 / 43.323 | 21.881 | 42 / 35 | 16.97 / 0.21 | `SAFE_STAND` 48.75 s |
| S2-03 | 1776 / 1383 | 15.309 | 25.206 / 40.763 | 25.324 | 45 / 41 | 5.25 / 17.07 | `SAFE_STAND` 33.24 s |
| S4-01 | 3748 / 3379 | 16.334 | 24.360 / 62.126 | 25.104 | 76 / 76 | 18.08 / 0.56 | `SAFE_STAND` 72.92 s |
| S4-02 | 1464 / 1169 | 17.095 | 26.291 / 37.486 | 27.608 | 42 / 42 | 108.32 / 69.00 | 横滚 −48.8° |
| S4-03 | 3291 / 2859 | 12.388 | 19.346 / 36.661 | 20.420 | 31 / 31 | 5.72 / 7.85 | `SAFE_STAND` 63.45 s |

**S1 直行 0.90 m。** 5/5 完成，整场 4/5、搬运段 2/5 的 Loop p99 < 20 ms。搬运段 ≥20 ms 比例用两轮原始 NPZ 按相同口径重算，Round 4 → Round 5 为 24/3,222（0.745%）→ 74/3,693（2.004%），本轮未见下降。第 05 次占其中 50 步。按 9.3 的落地和站高判据，5 次放箱至起身墙钟用时 1.865～2.524 s。

**S2 首按标定与 90° 转向。** `rot90 --calib_err_rpy_deg 1.30 5.52 0.0`。进入 `GROUND_VERIFY` 约 1 s 后按 `c`，3/3 首按即收到 `Calibrated` 和 `[READY]`，无 `tilt=999°`、无重按。每次均从无标定文件启动，结束后删除 `gemini335_calib.yaml`。窗口从按键前一帧至结果输出后第一帧，每次 6 步，均低于 20 ms。

| 会话 | 标定 roll / pitch ° | 内点 | 残差 ° / mm | 按键至结果 ms | 窗口 Loop p99 / max ms |
| :--- | :--- | :--- | :--- | :--- | :--- |
| S2-01 | 1.3964 / 5.6370 | 3752 | 0.3593 / +8.42 | 79.195 | 9.780 / 9.882 |
| S2-02 | 1.8250 / 6.5142 | 3892 | 0.4147 / +13.45 | 82.554 | 10.128 / 10.222 |
| S2-03 | 1.8513 / 6.3978 | 4227 | 0.0609 / +6.58 | 78.429 | 9.045 / 9.125 |

3/3 锁定站立。全程 Loop p99 < 20 ms 仅 01 达标。02 的 XY 为 16.97 cm，03 的 C2 为 17.07°，按上一轮 XY < 15 cm 参照和本轮 C2 < 15° 要求，仅 01 同时达标。两处超差在锁定附近的仿真位姿中已出现。[放箱逻辑](../scripts/sim2real/policy_runtime.py#L1212)使用[默认 0.55 m](../scripts/sim2real/policy_runtime.py#L355)的估计距离门槛，未将真值 C2 作为站立条件。

**S4 杂物避障。** 仿真 `--preset rot90 --clutter`，真值确认 `rot90_clutter`，主控 `--enable_avoidance --move_xy 1.0 -0.6`。3 次均在搜索阶段由 0 → 3 → 4，分别于 3.22 / 3.22 / 3.16 s 达到 4，此后未变。搬运段 **7,407/7,407 帧均为 4**，未记录 `Box lost` 或退回搜索。`clutter_contact_substeps` 依次为 0 / 0 / 0，搬运段 Loop p99 达标 0/3。

- 01 和 03 放箱站立，真值分别为 18.08 cm / 0.56° 和 5.72 cm / 7.85°。
- 02 箱心最高 0.503 m，主控 `roll_exceeded(-48.8deg)` 进入 `DAMPING_FAULT`。对齐[渲染位姿](../scripts/sim2real/virtual_g1_sim_bridge.py#L749)，故障日志最近帧约为仿真 28.302 s（采样间隔 0.05 s），桥端在 28.806 s 才锁存。锁存后非零增益步数为 0。其余 10 次搬运接收侧均未锁存。

**跨场景的第 7.3 秒延迟尖峰。** 回看 11 份搬运 NPZ，每份都在索引 364 或 365（从 0 起，距首帧 7.280～7.356 s）恰有一步 ≥20 ms，其中 6 次为全程最大值。同一步 Loop 为 25.806～106.554 ms，FSM 仅 3.912～6.460 ms。S1-01 索引 364 的 Loop 为 106.554 ms，下一帧时间戳间隔 106.556 ms。Round 4 的 9 份搬运记录在相同两帧只有 1 次超时。

建议优先对该窗口的 [LowState 读取与主循环](../scripts/sim2real/deploy_g1_onboard.py#L2313)分段计时，并记录 Python GC 起止时间。[序列化保护函数](../scripts/sim2real/deploy_g1_onboard.py#L1275)持有原绑定方法并挂回命令实例，存在循环引用的可能。本轮未采集 GC 事件，无法判定尖峰成因。全部 `CARRY_ACTIVE` 帧中共有 305 步达到或超过 20 ms，该窗口只占 11 步，其余超时仍需另查。

---

## 12. Round 6 开发机审核、GC 循环引用根除与本地验收（2026-12-27）

> 对应审核对象：远程 Ubuntu 22.04 WSL2（`i5-10210U` 4 核、插电最佳性能、真实 `unitree_sdk2py 1.0.1` + `cyclonedds 0.10.2`、零 PyTorch、`--no_stl --noise_scale 1.0 --action_delay_ms 12.0`）在 `commit f09aca8` 提交的 Section 11（Round 5，21 组原生 DDS 双进程实测）。

### 12.1 Round 5 远程重大里程碑（已彻底收口）

- **R5-1 S5 暂停恢复零漏包 (`PASS`)**：连续 10 次双向抓包（含第 08 次命中 CDR 预序列化、7 次命中 CRC），恢复后 **5,051/5,051 条 `LowCmd` 出站与回环入站均为 `0` 条 `kp>0`**，且 10/10 `summary_json` 逐物理步实测 **`rx_post_latch_applied_nonzero_kp_steps = 0`**（覆盖 30,564 个锁存后物理步）！
- **R5-0 离线门禁 (`PASS`)**：9/9 通过（含 TC-12 6c/10），且远程实测确认单线程无自旋将 Generator `max` 从 `42.80 ms` 压至 `23.26 ms`、Loop p99 压至 `6.334 ms`。
- **S1 完成率**：**`5/5` 放箱站立**（放箱起身 `1.87~2.52 s`，`TX WD = 0/0`）。
- **S2 首按标定**：**`3/3` 首按 `c` 一次成功**（`0` 次 `tilt=999°`），标定窗口 `Loop max = 9.13~10.22 ms`（`0` 步超时），`3/3` 放箱站立。
- **S4 建图与避障零碰撞**：**`7,407/7,407` 搬运帧障碍数恒为 `4`**、`Box lost = 0/3`、**`clutter_contact_substeps = 0 / 0 / 0`**（`2/3` 放箱站立，`18.08 cm / 0.56°` 与 `5.72 cm / 7.85°`）。

### 12.2 Round 5 剩余根因定位与 Round 6 修复清单

| 编号 | Round 5 远程精准定位（Section 11） | 根因确认 | Round 6 修复内容（已合入代码） |
| :--- | :--- | :--- | :--- |
| **F6-1** | **全 11 局在索引 `364/365`（`7.28~7.36 s`）准时爆发 `25~106 ms` 尖峰**，且 S1 搬运段 `≥20 ms` 比例反升（`0.745% → 2.004%`） | 远程推测完全命中！Round 5 的 `_guarded_serialize` 捕获了**绑定方法** `cmd.serialize` 并 `setattr` 挂回 `cmd`，在 100 Hz TX 下每秒制造 **100 个 42 对象强循环引用**（`cmd → closure → orig_ser → cmd`），触发高频 Gen0/Gen1 扫描并在第 ~730 包（**`7.30 s` = 50 Hz 索引 365**）准时触发 Gen2 全堆 GC 停顿 `25~106 ms`；且 100 Hz 对未变化的 50 Hz 指令重复执行 2× 填表 + CRC + 序列化。 | 1. **`deploy_g1_onboard.py` (`UnitreeG1LowLevelBridge`)**：改用**未绑定类方法 `type(cmd).serialize` + `try ... finally: delattr(cmd, "serialize")`**（彻底消除循环引用），复用预分配 `_dds_cmd_buf / _dds_damp_buf`（100 Hz 零对象分配），并按 50 Hz `_cmd_version` 缓存序列化字节（同帧第二拍免重填、免 CRC、免序列化，**削减 50% TX Python GIL 占用**），同时完整保留 Gate 1 + Gate 2 双防漏门禁。<br>2. 启动进循环前执行一次 `gc.collect()` 清理加载期垃圾，退出打印 `GC collections (gen0/1/2)`，并在 `run.npz` 增记分段耗时 **`read_ms`** 与 **`kin_vis_ms`**（供远程直接拆解任何残留尖峰）。<br>3. **`TC-12`（6d）**：新增 1,000 次连续 DDS `_publish_once()` 回归单测，强制断言 **`gc.collect() == 0`**（零循环垃圾）且 `CRC / serialize` 仅执行 `500` 次（50% 缓存命中）。 |
| **F6-2** | **原版 `orin_check.py:108` 仍显式传 `intra_threads=2`** 覆盖主控单线程默认，且未输出 `generator_p99_ms` | 构造函数显式参数未同步更新。 | **`orin_check.py`**：移除显式 `intra_threads=2`（与主控单线程无自旋默认值完全一致），并增补 `generator_p99_ms` 输出。 |
| **F6-3** | **S2-02/03 标定结果偏真值 `+0.5° / +0.9°`**（`1.83°/6.51°` vs 真值 `1.30°/5.52°`），影响 `S2-02` XY（`16.97 cm`）与 `S2-03` C2（`17.07°`） | `calibrate_ground()` 仅用单帧（带站立微晃）且迭代在残差 `< 1.0° / 15 mm` 即提前跳出，未继续精修。 | **`deploy_g1_onboard.py` (`calibrate_ground`)**：内部迭代收敛门槛收紧至 `< 0.15° / 4 mm`，并在实时相机/SHM 模式下采集 **3 个独立帧取 `(roll, pitch)` 中值**（异步子进程内完成，0 ms 阻塞 50 Hz 循环），有效抑制单帧站立微晃误差。 |

### 12.3 Round 6 本地验收数据（Windows 11, CPU ONNX, `--no_stl`）

- **6/6 自动化测试套件全过**（Suite 1~3 经 `sitecustomize.py` 严格屏蔽 `torch / sugar_rl / sugar_il`）：
  - `tests/test_sim2real_deployment.py`：**9/9 PASS**（`25.86 s`；`TC-12` 新增 **6d `gc.collect() == 0` 且 1,000 次发包仅 500 次 CRC/序列化** 通过）
  - `scripts/sim2real/orin_check.py --mode all --ddim_steps 4`：**PASS**（`Py3.8 AST 14/14 ok`，`tracker p50/p99 = 1.633 / 3.015 ms`，`generator p50/p99/max = 16.87 / 21.76 / 21.94 ms`，`loop_compute p50/p99 = 3.49 / 5.02 ms`）
  - `scripts/sim2real/build_g1_runner_bundle.py`：**PASS**（`23 files | 53.45 MiB`）
  - `test_gemini335_onboard_perception.py`、`test_v35_omni_upgrade.py`、`test_mujoco_sim2sim.py`：**3/3 PASS**
- **本地实时 GC 与分段耗时实测**（`S1` 带噪 12 ms 延迟 1,135 步）：**`GC collections (gen0/1/2) = [3, 0, 0]`**（全程 **0 次 Gen1 / 0 次 Gen2 GC**），`read p99 = 0.34 ms`、`kin_vis p99 = 5.27 ms`、`fsm p99 = 7.14 ms`、`loop p99 = 11.50 ms`、`TX WD = 0/0`。

### 12.4 Round 6 远程主机精简复测清单（请追加至 Section 13，勿改动 Section 1~12）

| 编号 | 复测项 | 核心验收指标 | 状态 |
| :--- | :--- | :--- | :--- |
| **R6-0** | 零 PyTorch 离线门禁 (`TC-01~TC-12` + `orin_check.py --mode all`) | `9/9 PASS`（含 `TC-12` 6d 零循环 GC 与 50% TX 缓存），且原版 `orin_check` 直接跑出单线程无自旋与 `generator_p99_ms` | 必测 |
| **R6-1** | **S5 `SIGSTOP/SIGCONT` 回归抽测（5~10 次）** | 验证零循环改写与 50 Hz 缓存后仍保持 **`0` 漏包** + `rx_post_latch_applied_nonzero_kp_steps == 0` | 必测（防回归） |
| **R6-2** | **S1 `straight`（3~5 次）** | 核对 **7.3 s（索引 364/365）尖峰彻底消失**、`GC (gen0/1/2)` 中 `gen2 == 0`、搬运段 `Loop p99 < 20 ms` 与 `≥20 ms` 步数大幅下降（如仍有超 20 ms 步，请附 `run.npz` 中 `read_ms / kin_vis_ms / compute_ms` 分段拆分） | 必测（F6-1 收口） |
| **R6-3** | **S2 `rot90` + `(+1.30°, +5.52°)` 倾角 + `c` 键标定（3 次）** | 核对 3 帧中值标定后 `roll/pitch` 贴近 `(1.30°, 5.52°)`、标定窗口与搬运段 `Loop p99 < 20 ms`、`c2_err < 15°` 与落点精度 | 必测（F6-1+F6-3 收口） |
| **R6-4** | **S4 `rot90_clutter`（2~3 次）** | 核对 `obs == 4`、`clutter == 0`、搬运段 `Loop p99` 下降及 `SAFE_STAND` 完成情况 | 必测（F6-1 收口） |
| **实机/Orin** | `R1~R6`、`B1~B3`、Jetson Orin NX `trtexec` FP16 引擎编译 | 保持 **`PENDING_REAL`** | `PENDING_REAL` |

---

## 13. Round 6 远程精简复测（2026-12-27，北京时间）

**第 12.4 节的五项复测中，四项通过，S4 未通过。** 11 次搬运中，10 次放箱站立且搬运段 Loop p99 低于 20 ms。各项判定按本轮清单，S1-05 虽完成放箱，落点偏差仍达 18.90 cm。

| 12.4 项目 | 判定 | 实测摘要 |
| :--- | :--- | :--- |
| R6-0 离线 | **PASS** | 9/9 通过，TC-12 6d 零循环垃圾、CRC 与序列化各省 50%。原版自检输出 `generator_p99_ms=32.09`。 |
| R6-1 S5 | **PASS** | 10/10 恢复后双向零漏包，锁存后施加非零增益的物理步为 0。 |
| R6-2 S1 | **PASS** | 5/5 放箱站立。7.3 s 尖峰未复现，Gen2 为 0。搬运段 Loop p99 均 < 20 ms，6 步 ≥20 ms。 |
| R6-3 S2 | **PASS** | 3/3 首按标定、放箱站立、C2 < 15°。标定窗口与搬运段 Loop p99 均 < 20 ms。 |
| R6-4 S4 | **FAIL** | 3/3 搬运时障碍数恒为 4。01 有 138 个接触子步，03 横滚超限。仅 02 满足全部条件。 |
| 实机 R1～R6、B1～B3 与 Jetson Orin NX `trtexec` FP16 | `PENDING_REAL` | 未连接实机，未编译引擎。 |

**环境与执行。** 测试版本 [`b1d96ac`](https://github.com/yzm671/sugar-fusion/commit/b1d96ac03ac39d528dd272e36708d361eb64d82b)。i5-10210U（4 核 8 线程），WSL2 Ubuntu 22.04.5，Python 3.10.12，MuJoCo 3.5.0，ONNX Runtime 1.22.0 CPU。Windows 接电“最佳性能”，每 5 s 核对实际与生效模式，覆盖测试前后的 161 次采样全部符合，结束后恢复原配置。独立虚拟环境不继承系统或用户包，`find_spec('torch') is None`。干净克隆，使用仓库 `box_spec.json`，未生成额外模型资产，未使用外部 DDS 适配脚本。

离线门禁后按清单顺序串行运行 21 组无窗口仿真，`unitree_sdk2py 1.0.1 + cyclonedds 0.10.2`。仿真 `--transport dds --no_stl --noise_scale 1.0 --action_delay_ms 12.0`，主控 `--lowlevel_transport dds --camera_source shm --ddim_steps 4`。两端均用 `--dds_domain_id 1 --dds_interface lo`，每组网络命名空间仅启用回环。OMP、MKL、OpenBLAS、llvmpipe 各 1 线程，默认 CPU 调度。渲染与 SHM 检测各有独立子进程。

**数据复核。** 每组执行 `analyze_run_npz.py <run.npz> --sim_truth <summary_json>` 和 `--json`。22,848 步数值字段均有限，全程 p99 独立重算一致，42 份分析输出重跑后逐字节一致。

### 13.1 R6-0 离线门禁

按交接文档设置 `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`，原命令各执行一次，均以 0 退出。

- `python -u tests/test_sim2real_deployment.py` 通过 **9/9**（21.888 s，无跳过）。TC-08 放箱锁定，723 步，误差 7.9 cm。TC-09 独立包自检通过。TC-11 内置 UDP 双进程 325 步，FSM / Loop p99 为 10.63 / 13.78 ms，TX WD 0。
- [TC-12 第 6d 项](../tests/test_sim2real_deployment.py#L922)断言全部通过。500 次控制更新，每次连续调用两次 `_publish_once`，共 1,000 次。计数桩测得 CRC 和序列化各 500 次，结束时 `gc.collect() == 0`，命令对象未残留实例级 `serialize`。50% 指这组单测中省去的调用比例。
- `python -u scripts/sim2real/orin_check.py --mode all --ddim_steps 4` 通过，Py3.8 AST 14/14，3 个 ONNX 均为 `opset=16, trt85_safe=True, forbidden=[]`，A* p50 为 1.439 ms。

| 原版自检 | p50 ms | p99 ms | max ms |
| :--- | :--- | :--- | :--- |
| Tracker | 2.315 | 4.267 | — |
| Generator，DDIM 4 | 22.12 | 32.09 | 32.88 |
| Loop 计算 | 5.145 | 9.629 | — |

[原版脚本](../scripts/sim2real/orin_check.py#L108)已使用主控默认线程数并直接输出 [`generator_p99_ms`](../scripts/sim2real/orin_check.py#L188)（默认 10 次 Generator 计时）。另以相同默认构造参数读取 Tracker、Encoder、Denoiser 三个 ORT 会话，均为 `intra_op=1, inter_op=1`，两项 `allow_spinning=0`。表中为本机 CPU 原命令输出，横线代表未输出。

### 13.2 R6-1 S5 双向抓包与逐物理步复核

**连续 10 次均通过。** 恢复后出站及回环入站各检出 **0 条 `kp>0`**，5,049 条 `LowCmd` 全部满足 29 关节 `kp=0, kd=8.0`。10 份 `summary_json` 均为 `rx_watchdog_latched=true`、`rx_rejected_stale_kp_cmds=0`、`rx_post_latch_applied_nonzero_kp_steps=0`。

每次在 `straight` 进入 `CARRY_ACTIVE` 约 0.7 s 后，按最近 12 个出站包的节拍错开暂停时机，仅向主控发送 `SIGSTOP` / `SIGCONT`。恢复后持续抓包约 5 s。出站只读记录 `PACKET_OUTGOING`，入站用 `tcpdump -Q in`。两侧各捕获 69,810 个 RTPS 数据报，载荷及重复次数一致，内核丢包 0。按写者和序号配对 10,117 条命令，逐包核验 SDK CRC、序号与 29 个关节的增益，无缺号或重复。

首包时间相对请求 `SIGCONT` 前的时间戳。锁存时间取 `rx_watchdog_latch_sim_t`，从仿真启动算起。末列为[锁存后施加非零增益的物理步数](../scripts/sim2real/virtual_g1_sim_bridge.py#L707)。

| S5 | 暂停 ms | 暂停时 TX 栈 | TX WD | 恢复后包数 | 首包序号 · TX / RX ms | 非零包 TX / RX | 锁存时间 s | 非零步数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | 1200.411 | CDR 预序列化 | 2 | 506 | 504 · 2.153 / 2.212 | 0 / 0 | 6.940 | 0 |
| 02 | 1200.709 | CDR 预序列化 | 2 | 506 | 502 · 3.017 / 3.043 | 0 / 0 | 6.820 | 0 |
| 03 | 1200.407 | 底层写入 | 1 | 504 | 510 · 0.749 / 0.787 | 0 / 0 | 6.760 | 0 |
| 04 | 1200.625 | CDR 预序列化 | 2 | 506 | 508 · 1.831 / 1.887 | 0 / 0 | 6.574 | 0 |
| 05 | 1200.528 | 底层写入 | 2 | 505 | 515 · 0.742 / 0.776 | 0 / 0 | 6.758 | 0 |
| 06 | 1200.613 | 底层写入 | 2 | 505 | 505 · 0.851 / 0.891 | 0 / 0 | 6.640 | 0 |
| 07 | 1200.665 | TX 循环 | 1 | 504 | 506 · 2.194 / 2.232 | 0 / 0 | 6.698 | 0 |
| 08 | 1200.564 | CDR 预序列化 | 2 | 505 | 509 · 1.309 / 1.351 | 0 / 0 | 6.470 | 0 |
| 09 | 1200.318 | TX 循环 | 2 | 504 | 511 · 1.435 / 1.512 | 0 / 0 | 6.676 | 0 |
| 10 | 1200.441 | TX 循环 | 0 | 504 | 508 · 3.058 / 3.061 | 0 / 0 | 6.680 | 0 |

- **暂停位置。** 只读线程栈确认 01、02、04、08 停在 [CDR 预序列化](../scripts/sim2real/deploy_g1_onboard.py#L1347)内部。03、05、06 停在 `cyclonedds/pub.py:189`，其余在 TX 循环。10 次均进入 `DAMPING_FAULT`，前 9 次记录 `lowcmd_watchdog_latched`，第 10 次由主循环检测 `control_loop_stall(1220.7ms>120.0ms)`，TX WD 为 0。
- **信号边界。** 03、05、06、07、09、10 各有一条正增益指令在请求暂停后 0.042～0.316 ms 入站，均在接收锁存前到达，距恢复约 1.2 s。10 次在恢复前均有桥端日志显示仿真时间已超过锁存时刻。按 `(sim_sec − rx_watchdog_latch_sim_t) / 0.002` 合计 30,963 个锁存后物理步。零漏包结论限于本轮观察范围。
- **相邻载荷。** 从搬运开始到请求暂停，729 对相邻出站命令中 365 对的 CDR 载荷逐字节一致（50.07%）。这与 50 Hz 更新、100 Hz 发布相符。实际缓存命中次数无法单凭包内容判定。10 次退出时 GC（gen0/1/2）均为 `[1, 0, 0]`。

### 13.3 搬运结果

11 次均进入 `CARRY_ACTIVE`，TX WD / 写失败均为 0 / 0。以主控 `Placement latched -> SAFE_STAND` 和 NPZ 状态共同确认完成。成功后继续观察 2.5 s，先请求仿真桥保存终值，再按 `o` 收尾。成功时末帧 `DAMPING_HOLD` 来自手动退出。

全程取 `analyze_run_npz.py` 输出。搬运段筛选 `fsm_state == "CARRY_ACTIVE"`，以 `loop_total_ms` 计算 p99 和 ≥20 ms 步数。GC 列为[主控启动清理后](../scripts/sim2real/deploy_g1_onboard.py#L2421)至[退出保存 NPZ 后](../scripts/sim2real/deploy_g1_onboard.py#L2552)打印的各代回收次数增量。XY / C2 为仿真终值，锁定时间从首个 NPZ 时间戳算起。

| 会话 | GC 0/1/2 | 全程 FSM / Loop p99 ms | 搬运 Loop p99 / max ms | 搬运 ≥20 ms / 步数 | XY cm / C2 ° | 放箱锁定或退出 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S1-01 | 1/0/0 | 7.258 / 11.096 | 10.128 / 14.246 | 0 / 705 | 3.47 / 8.49 | `SAFE_STAND` 18.44 s |
| S1-02 | 1/0/0 | 6.761 / 11.869 | 14.140 / 20.705 | 1 / 706 | 3.88 / 4.88 | `SAFE_STAND` 18.42 s |
| S1-03 | 1/0/0 | 8.108 / 12.824 | 14.849 / 21.269 | 2 / 695 | 7.35 / 5.52 | `SAFE_STAND` 18.24 s |
| S1-04 | 1/0/0 | 9.299 / 13.122 | 15.096 / 27.574 | 2 / 706 | 9.61 / 5.96 | `SAFE_STAND` 18.45 s |
| S1-05 | 1/0/0 | 5.941 / 9.576 | 9.993 / 27.616 | 1 / 766 | 18.90 / 2.62 | `SAFE_STAND` 19.63 s |
| S2-01 | 1/0/0 | 6.819 / 10.631 | 10.914 / 18.329 | 0 / 1559 | 5.74 / 12.97 | `SAFE_STAND` 36.70 s |
| S2-02 | 1/0/0 | 8.076 / 12.785 | 12.819 / 29.495 | 3 / 1433 | 4.28 / 12.28 | `SAFE_STAND` 34.12 s |
| S2-03 | 1/0/0 | 8.546 / 13.441 | 13.130 / 43.659 | 5 / 1466 | 9.85 / 1.30 | `SAFE_STAND` 34.83 s |
| S4-01 | 1/0/0 | 10.944 / 16.396 | 16.796 / 59.074 | 23 / 4237 | 8.96 / 6.83 | `SAFE_STAND` 90.49 s |
| S4-02 | 1/0/0 | 11.820 / 19.562 | 19.515 / 30.281 | 25 / 2936 | 3.05 / 3.66 | `SAFE_STAND` 65.04 s |
| S4-03 | 1/0/0 | 14.320 / 21.956 | 23.323 / 51.868 | 18 / 1035 | 75.08 / 44.82 | `roll_exceeded(51.6deg)` |

#### R6-2 S1 直行 0.90 m（`straight`）

**5/5 放箱站立，5/5 搬运段 Loop p99 低于 20 ms，Gen1 和 Gen2 回收均为 0。** 全程 5,293 步有 8 步 ≥20 ms，其中 6 步在搬运段。搬运段超时比例从 Round 5 的 74/3,693（2.004%）降至 6/3,578（0.168%）。05 落点误差 18.90 cm，虽已站立，仍超过 15 cm 参照值。

逐次对齐 NPZ 索引 364 / 365（从 0 起）。旧版五次均在这两帧之一超时。本轮这 10 帧最高 9.289 ms，扩大到首帧后 7.1～7.5 s，最高 11.433 ms，未见固定时刻尖峰。

| S1 | Round 5 帧 364 / 365 ms | Round 6 帧 364 / 365 ms | 7.1～7.5 s 内 max ms | 搬运段 p99 读状态 / 运动学及视觉 / FSM ms |
| :--- | :--- | :--- | :--- | :--- |
| S1-01 | 106.554 / 8.303 | 5.890 / 6.785 | 7.563 | 1.235 / 3.196 / 6.815 |
| S1-02 | 6.966 / 31.248 | 7.293 / 6.929 | 9.166 | 1.285 / 4.195 / 7.303 |
| S1-03 | 10.036 / 42.032 | 5.734 / 5.552 | 7.765 | 1.411 / 3.825 / 8.559 |
| S1-04 | 5.902 / 35.273 | 7.598 / 9.289 | 11.433 | 1.319 / 3.903 / 10.644 |
| S1-05 | 6.348 / 35.396 | 5.531 / 5.285 | 8.003 | 1.169 / 3.363 / 6.659 |

**S1 全部 ≥20 ms 记录。** `read_ms` 计至[读完 LowState](../scripts/sim2real/deploy_g1_onboard.py#L2442)，`kin_vis_ms` 计至[进入 FSM 前](../scripts/sim2real/deploy_g1_onboard.py#L2512)，包含运动学、定位及异步视觉结果处理。`compute_ms` 为 FSM 计时。其余耗时为 Loop 减去这三段，按原始数值计算。耗时单位为 ms。

| 会话 | 索引 | 时间 s | 状态 | `read_ms` | `kin_vis_ms` | `compute_ms` | 其余 | Loop |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S1-01 | 133 | 2.660 | `GROUND_VERIFY` | 0.795 | 1.555 | 18.931 | 0.090 | 21.371 |
| S1-02 | 427 | 8.540 | `CARRY_ACTIVE` | 1.102 | 2.631 | 16.912 | 0.060 | 20.705 |
| S1-03 | 133 | 2.660 | `GROUND_VERIFY` | 0.703 | 1.273 | 20.340 | 0.062 | 22.378 |
| S1-03 | 723 | 14.463 | `CARRY_ACTIVE` | 2.157 | 4.609 | 13.849 | 0.117 | 20.733 |
| S1-03 | 724 | 14.483 | `CARRY_ACTIVE` | 1.392 | 6.481 | 13.361 | 0.036 | 21.269 |
| S1-04 | 385 | 7.700 | `CARRY_ACTIVE` | 1.285 | 3.658 | 17.076 | 0.042 | 22.062 |
| S1-04 | 433 | 8.664 | `CARRY_ACTIVE` | 1.539 | 3.455 | 22.536 | 0.044 | 27.574 |
| S1-05 | 709 | 14.181 | `CARRY_ACTIVE` | 1.034 | 10.449 | 16.102 | 0.032 | 27.616 |

6 个搬运段超时步中，`compute_ms` 均为耗时最长的一段，仅 S1-04 索引 433 的该段单独超过 20 ms。最慢一步为 S1-05 索引 709，运动学及视觉处理 10.449 ms，FSM 16.102 ms，整步 27.616 ms。另两步均在 `GROUND_VERIFY` 索引 133。

#### R6-3 S2 转向与标定

仿真 `--preset rot90 --calib_err_rpy_deg 1.30 5.52 0.0`，主控 `--move_xy 0.90 0.0`，进入 `GROUND_VERIFY` 约 1 s 后按 `c`。3/3 首按收到 `Calibrated` 与 `[READY]`，无需重按。每次均从无标定文件启动，记录结果后删除 `gemini335_calib.yaml`。标定窗口取按键前一帧至结果后第一帧，三次合计 0 步 ≥20 ms。

| 会话 | 标定 roll / pitch ° | 相对注入值 Δroll / Δpitch ° | 内点 | 按键至结果 ms | 窗口步数 | 窗口 Loop p99 / max ms |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S2-01 | 1.4233 / 5.4192 | +0.1233 / -0.1008 | 3667 | 238.778 | 14 | 7.834 / 7.896 |
| S2-02 | 1.3150 / 5.7862 | +0.0150 / +0.2662 | 3640 | 178.912 | 11 | 7.011 / 7.012 |
| S2-03 | 1.1781 / 5.1331 | -0.1219 / -0.3869 | 3643 | 223.115 | 13 | 10.734 / 10.881 |

按保存的标定值减去注入值计算偏差。三次 roll / pitch 平均绝对误差由 Round 5 的 0.391° / 0.663° 降至 0.087° / 0.251°。本轮[标定逻辑](../scripts/sim2real/deploy_g1_onboard.py#L484)最多采样 3 次，对有效样本取中值，复核失败可[回退至最佳样本](../scripts/sim2real/deploy_g1_onboard.py#L571)。原生日志未输出有效帧数或回退标志，无法逐次确认恰好采用了 3 个不同的有效帧。

3/3 均放箱站立，标定窗口和搬运段 Loop p99 均 < 20 ms，C2 < 15°、XY < 15 cm。搬运段超时比例由 Round 5 的 82/5,002（1.639%）降至 8/4,458（0.179%）。

#### R6-4 S4 转向与避障

仿真 `--preset rot90 --clutter`（`rot90_clutter`），主控 `--enable_avoidance --move_xy 1.0 -0.6`。三次均在 `SEARCH_AND_STAND` 确认 4 个障碍，搬运段 **8,208/8,208 步为 4**，无 `Box lost`。2/3 达到 `SAFE_STAND`，仅 02 同时满足零接触、搬运段 Loop p99 < 20 ms 和放箱站立。

| 会话 | 首次确认 4 个障碍 s（NPZ） | obs=4 / 搬运步数 | 接触子步 | 搬运 FSM p99 ms | 搬运最慢步索引 | 该步 read / kin_vis / compute ms |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| S4-01 | 3.200 | 4237/4237 | 138 | 11.242 | 1120 | 1.059 / 34.786 / 23.173 |
| S4-02 | 3.420 | 2936/2936 | 0 | 11.780 | 308 | 1.064 / 3.324 / 25.796 |
| S4-03 | 3.440 | 1035/1035 | 0 | 15.239 | 1107 | 2.072 / 21.042 / 28.699 |

- **01 在举箱前出现杂物接触。** 仿真第 26、27、28、29 秒的累计接触子步依次为 0、37、80、138，此前箱心最高 0.143 m。此后计数未再增长，最终放箱站立。[仿真桥](../scripts/sim2real/virtual_g1_sim_bridge.py#L733)每个 2 ms 物理步至多计一次，138 步合计 276 ms，无法从该计数推断独立碰撞次数或接触部位。
- **03 举箱后横滚超限。** 只读 SHM 采样显示仿真 26.352 s 箱心高 0.508 m，27.002 s 骨盆已降至 0.170 m。主控记录 `roll_exceeded(51.6deg)` 并进入 `DAMPING_FAULT`，表中 XY / C2 为故障终值。桥端随后在仿真 27.608 s 锁存，锁存后非零增益步数为 0。以 NPZ 首帧计，18 个超时步中 14 个集中在 21.53～22.40 s，最慢步在 22.230 s，故障帧在 26.904 s，耗时 9.939 ms。现有记录无法确定跌倒原因。

**延迟变化。** S4 搬运段 Loop p99 从 Round 5 的 20.420～27.608 ms 降至 16.796～23.323 ms。低于 20 ms 的次数由 0/3 提高至 2/3，≥20 ms 步数占比由 149/7,407（2.012%）降至 66/8,208（0.804%）。11 次搬运在 7.1～7.5 s 均未超时。全部 16,244 个搬运步仍有 80 步 ≥20 ms，其中 66 步来自 S4。以每步中最耗时的分段归类，80 步中 FSM 占 65 步，运动学及视觉占 14 步，读取状态占 1 步。

---

## 14. Round 7 开发机审核、S4 抬箱护栏与 A\* 无损加速验收（2026-12-27）

> 对应审核对象：远程 Ubuntu 22.04 WSL2（`i5-10210U` 4 核、插电最佳性能、真实 `unitree_sdk2py 1.0.1` + `cyclonedds 0.10.2`、零 PyTorch、`--no_stl --noise_scale 1.0 --action_delay_ms 12.0`）在 `commit 7a736d8` 提交的 Section 13（Round 6，21 组原生 DDS 双进程实测）。

### 14.1 Round 6 远程收口里程碑（4/5 PASS，仅 S4 待收口）

- **R6-0 离线门禁 (`PASS`)**：`9/9` 通过（`TC-12` 6d 零循环垃圾 `gc.collect() == 0`、CRC/序列化各省 50%），原版 `orin_check.py` 直接采用单线程无自旋并输出 `generator_p99_ms=32.09`。
- **R6-1 S5 暂停恢复 (`PASS`, 10/10)**：4 次命中 CDR 预序列化、3 次命中底层写入、3 次命中 TX 循环，恢复后双向 **5,049/5,049 条 `LowCmd` 零 `kp>0` 漏包**，锁存后 **30,963 个物理步 0 步施加非零增益**，相邻载荷 50.07% 逐字节一致，全程 `GC = [1, 0, 0]`。
- **R6-2 S1 直行 (`PASS`, 5/5)**：**5/5 `SAFE_STAND`**，7.3 s（索引 364/365）尖峰彻底清零（全 11 局 7.1~7.5 s 无任何超时、`GC` Gen1/Gen2 全部为 `0`），搬运段 `Loop p99 = 9.99~15.10 ms`，`≥20 ms` 占比由 `2.004%` 骤降 **12×** 至 **`0.168%`**（6/3,578）。
- **R6-3 S2 标定 (`PASS`, 3/3)**：**3/3 首按 `c` 成功**、`roll/pitch` 绝对误差均值由 `0.391°/0.663°` 压降至 **`0.087°/0.251°`**，标定窗口 `0` 步 ≥20 ms（`Loop max = 7.01~10.88 ms`），**3/3 `SAFE_STAND` 且全部 `XY < 15 cm`、`C2 < 15°`**，搬运段 `≥20 ms` 占比由 `1.639%` 骤降 **9×** 至 **`0.179%`**。

### 14.2 Round 6 唯一未通过项（`R6-4 S4`）根因定位与 Round 7 修复清单

| 编号 | Round 6 远程现象（Section 13） | 根因定位（本地复现实证） | Round 7 修复内容（已合入代码） |
| :--- | :--- | :--- | :--- |
| **F7-1** | **连续两轮 S4 在刚抬箱至 `0.50 m` 时横滚翻倒**：Round 5 `S4-02`（`max_oz=0.503 m`, `roll=-48.8°`）与 Round 6 `S4-03`（`oz=0.508 m`, `roll=+51.6°`）；本地带 35 ms 规划延迟复现 `seed=45` 同点位 `roll=-47.6°` 翻倒（`t=27.24 s`, `max_oz=0.373 m`） | `has_lifted_box` 在深蹲箱底刚离地（`pelvis_z=0.42~0.46 m`, `pitch=34°`, `oz=0.18~0.22 m`）即翻转为 `True`，`_plan_carry_avoid_b` 在 `0.10 s` 内瞬间将 `t_pos_b` 从 `[+0.86, +0.97]` 拉偏至 `[+0.29, +0.99] -> [0.0, +0.94]`（**90° 侧向绕障突变**）并把重规划间隔砍半（`24 -> 12` 步），引发深蹲持重失衡侧翻。 | **`scripts/sim2real/policy_runtime.py`**：新增抬箱直立完成门禁 `_lift_stand_complete`（`pelvis_z_m >= 0.62 m` 且 `est_obj_z_m >= rest_z + 0.30 m`，保底 55 步 / 1.1 s）。深蹲起身约 0.8 s 内暂不切入 `_plan_carry_avoid_b`、暂不锁 C2/staging 侧拉、保持正常 `24` 步规划周期；站稳后再无缝切入携箱绕障。对照实测：此前翻倒的 `seed=45`（35 ms 延迟）直接转为 **`0` 碰撞 `SAFE_STAND`（`6.98 cm / 5.93°`）**。 |
| **F7-2** | **S4 独占全量 `≥20 ms` 帧的 `66/80`（82.5%）**，`S4-02 idx 308` 刚入搬运即爆 `compute=25.80 ms`，`S4-03` 搬运段 `Loop p99=23.32 ms` | `_plan_empty_avoid_b` 每次重规划在 50 Hz 同步线程里连续执行最多 3 次独立 A\*，哪怕第 1 个抓取面已找到更优路径，仍对被严格支配的远端/被挡面跑满 `3.5 ms` 超时（单次微基准中 1 个不可达面烧掉 60% 耗时）；且 `obstacle_planner.py` 对全图无条件分配 `dist_from_start/goal`、`pad_m=1.60` 偏大、每 64 步才查一次 deadline。 | **`scripts/sim2real/policy_runtime.py` + `scripts/sim2real/obstacle_planner.py`**：1. `_plan_empty_avoid_b` 加入**严格数学等价的分支定界剪枝**（`lb_score = d_pk + prox + hyst >= best_score` 直接跳过，路径完全等价零退化）；2. `obstacle_planner.py` 按需计算 `dist_from_start/goal`、deadline 检查粒度由 64 缩至 16，调用 `pad_m` 调至 `1.25 m`（`max_time_ms=3.0`）。保留原有零碰撞接近阈值与 `detour_generator_call_interval=12` 不变。 |
| **F7-3** | **S4 `kin_vis_ms` 在 4 核 CPU 下偶发 `21~35 ms` 调度抢占**；另 Section 13.3 S2 备注原生日志未打印 3 帧中值实际采用的帧数与回退标志 | S4 接近段 `gemini_vision_proc` 以 `18 Hz (0.055 s)` 跑障碍聚类且主循环以 `28.6 Hz (0.035 s)` 管道发包，与 500 Hz 物理、20 Hz 渲染、50 Hz Tracker、Generator 线程争抢 4 核；`calibrate_ground()` 未透出 `frames/fallback`。 | **`scripts/sim2real/deploy_g1_onboard.py`**：1. `_shm_vision_worker_proc` `detect` 节拍调至 `0.080 s (12.5 Hz)`（50 Hz IMU+LIO 帧间补偿），`submit_async_state` 管道发包调至 `0.065 s (15 Hz)`，显著降低 4 核争用；2. `calibrate_ground()` 透出 `last_calib_frames_used` 与 `last_calib_fallback`，并在 `Calibrated ...` 日志打印 `frames=%d, fallback=%s`。 |
| **F7-4** | **双进程部署仿真版机身晃动偏大**（`SAFE_STAND` 脚/腰高频抖动 `0.19°~0.24°`、全程脚踝抖动 `0.32°`） | `virtual_g1_sim_bridge.py` 每 10 步才睡 `19 ms` 造成 `LowState` 0~19 ms 陈旧与 `LowCmd` 0~19 ms 等待拍频，叠加上 `UnitreeG1LowLevelBridge._tx_loop` 10 ms 盲睡，把实际双进程闭环总延迟推至 `32~55 ms`（踩穿零延迟训练 Tracker 的 `~30 ms` 稳定红线）。 | 1. **`deploy_g1_onboard.py`**：`set_command()` / `set_pure_damping()` / `latch_damping_fault()` 通过 `_tx_wake_evt` 即时唤醒 `_tx_loop`（新指令 `<0.1 ms` 发出，真机与仿真同时削减 0~10 ms 死延迟，仍保留 100 Hz 心跳与 120 ms 看门狗）；<br>2. **`virtual_g1_sim_bridge.py`**：由 `step_idx % 10 == 0` 改为 `step_idx % 2 == 0`（4 ms 均匀步进），彻底消除 19 ms 突发睡与时钟拍频。<br>3. **`TC-12` 第 13 项**：新增即时 TX 唤醒回归单测。 |

### 14.3 Round 7 本地验收数据（Windows 11, CPU ONNX, `--no_stl`）

- **6/6 自动化测试套件全过**（Suite 1~3 经 `sitecustomize.py` 严格屏蔽 `torch / sugar_rl / sugar_il`）：
  - `tests/test_sim2real_deployment.py`：**9/9 PASS**（`23.51 s`；`TC-11` 双进程闭环 `fsm_p99 = 4.56 ms, loop_p99 = 6.43 ms, ls_age_max = 0.0 ms, wd = 0`；`TC-12` 新增 **第 11 项**半蹲抬箱绕障护栏单测与 **第 12 项** 3 帧中值 `frames=3, fallback=False` 单测全过）
  - `scripts/sim2real/orin_check.py --mode all --ddim_steps 4`：**PASS**（`Py3.8 AST: checked=14 ok=True`，`tracker p50/p99 = 1.490 / 2.651 ms`，`generator p50/p99/max = 17.84 / 18.98 / 19.03 ms`，`astar p50 = 1.184 ms`，`loop_compute p50/p99 = 3.368 / 5.357 ms`）
  - `scripts/sim2real/build_g1_runner_bundle.py`：**PASS**（`23 files | 53.45 MiB`）
  - `test_gemini335_onboard_perception.py`、`test_v35_omni_upgrade.py`、`test_mujoco_sim2sim.py`：**3/3 PASS**
- **本地双进程 S1 延迟降晃对比验收（`12 ms` 延迟 + `1.0x` 噪声，1,395 步）**：`SAFE_STAND` 腿/腰/臂高频抖动由 `0.24° / 0.19° / 0.17°` 降至 **`0.04° / 0.04° / 0.05°`**（降 4~6×），`LowState Age` 由 `14.32 / 18.16 ms` 降至 **`0.00 / 0.00 ms`**，全程脚踝抖动降至 **`0.179°`**，`Loop p99 / max = 13.02 / 17.99 ms`（0 步 ≥ 20 ms），落点 **`5.1 cm / 5.6°`**。
- **本地双进程 S4 (`rot90_clutter`, UDP + LIO + SHM, `noise_scale=1.0`, `action_delay_ms=12.0`, `--enable_avoidance --move_xy 1.0 -0.6`) 完整闭环实测**：
  - 状态机：`PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND`（`3,577` 步 / `71.99 s`）
  - 实时性 & GC：`FSM p50/p99/max = 4.50 / 9.19 / 16.04 ms`（**全程 0 步 ≥ 20 ms**）、`Loop p50/p99 = 7.35 / 14.11 ms`、`TX WD = 0/0`、`GC collections (gen0/1/2) = [3, 0, 0]`
  - 避障与落点：`Confirmed World Obstacles = 4`、**`clutter_contact_substeps = 0`**、`max_obj_z = 0.741 m`、`final_c2_yaw_err_deg = 0.38°`

### 14.4 Round 7 远程主机极简收口复测清单（请追加至 Section 15，勿改动 Section 1~14）

> `R6-1 (S5)` 与 `R6-2 (S1)` 已在 Round 6 全量收口，本轮仅需验证离线门禁 + `S4` 收口 + `S2` 标定日志抽验（共 4~6 局即可）：

| 编号 | 复测项 | 核心验收指标 | 状态 |
| :--- | :--- | :--- | :--- |
| **R7-0** | 零 PyTorch 离线门禁 (`TC-01~TC-12` + `orin_check.py --mode all`) | `9/9 PASS`（含 `TC-12` 第 11 项半蹲抬箱护栏与第 12 项 3 帧标定元数据）+ `orin_check` 通过 | 必测 |
| **R7-1** | **S4 `rot90_clutter` 原生 DDS（3~5 次）** | 核对 `obs == 4`、`clutter_contact_substeps == 0`、**抬箱起身无横滚翻倒**、搬运段 `Loop p99 < 20 ms` 且 `≥20 ms` 步数进一步下降、进入 `SAFE_STAND` | 必测（F7-1/2/3 收口） |
| **R7-2** | **S2 `rot90` + `(+1.30°, +5.52°)` 倾角 + `c` 键标定（1 次抽验）** | 核对原生日志清晰打印 `frames=3, fallback=False`（或实际帧数/回退标志），且首按标定 + `SAFE_STAND` 无回归 | 抽验（F7-3） |
| **实机/Orin** | `R1~R6`、`B1~B3`、Jetson Orin NX `trtexec` FP16 引擎编译 | 保持 **`PENDING_REAL`** | `PENDING_REAL` |

---

## 15. Round 7 / 7b 合并复测（2026-12-27，北京时间）

> 本轮在 [`d011142`](https://github.com/yzm671/sugar-fusion/commit/d011142fb3ad5c8c38a986e54f24ae917dfa5272) 上完成第 14.4 节及追加的降晃、暂停恢复抽验。**S4 未收口。** 五次都识别出 4 个障碍，只有 01、03 同时满足零杂物接触、起身不翻倒、搬运段 Loop p99 < 20 ms 和放箱后进入 `SAFE_STAND`。02 在抬箱起身时横滚翻倒。

| 项目 | 判定 | 实测结果 |
| :--- | :--- | :--- |
| R7-0 离线门禁 | **PASS** | 9/9，无跳过，含 TC-12 第 11～13 项。原版 `orin_check` 通过。 |
| R7-1 S4 | **FAIL** | 5/5 全搬运段 `obs == 4`，3/5 零杂物接触，3/5 搬运段 Loop p99 < 20 ms，2/5 完成。 |
| R7-2 S2 标定 | **PASS** | 首按 `c` 成功，原生日志含 `frames=3, fallback=False`，放箱站立，XY / C2 为 6.78 cm / 1.63°。 |
| R7-2 降晃 | **部分改善** | S1、S2、S4 全程踝部指标分别降低 6.2%、11.3%、9.4%。S1 成功放箱，但站立段腿、腰抖动增大，搬运段 Loop p99 为 20.930 ms。 |
| R7-3 S5 | **PASS** | 3/3 恢复后双向均为 0/1,509 条 `kp>0`，锁存后施加非零 `kp` 的物理步为 0/9,006。 |
| 实机 R1～R6、B1～B3 与 Jetson Orin NX `trtexec` FP16 | `PENDING_REAL` | 未连接实机，未编译引擎。 |

**环境与口径**

- i5-10210U，4 核 8 线程，WSL2 Ubuntu 22.04.5，Python 3.10.12 隔离环境，`find_spec("torch") is None`。MuJoCo 3.5.0、ONNX Runtime 1.22.0 CPU、真实 `unitree_sdk2py 1.0.1` 和 `cyclonedds 0.10.2`。插电最佳性能，覆盖离线和全部仿真的 89 次电源采样均符合，结束后恢复原配置。
- 使用仓库 `box_spec.json`，未手工生成资产，未修改受跟踪源码，未使用外部 DDS 适配脚本。10 局串行、无窗口，每局双进程独立运行，网络仅启用回环。桥端 `--transport dds --no_stl --noise_scale 1.0 --action_delay_ms 12.0`，主控 `--lowlevel_transport dds --camera_source shm --ddim_steps 4`，两端 `--dds_domain_id 1 --dds_interface lo`。仿真时 OMP、MKL、OpenBLAS、llvmpipe 各 1 线程。
- 每局执行 `analyze_run_npz.py <run.npz> --sim_truth <summary_json>` 及 `--json`，复算的 20 份输出逐字节一致。全程取分析器结果，搬运段按 `fsm_state == "CARRY_ACTIVE"` 重算 `loop_total_ms` 分位数和 ≥20 ms 步数。主控报告 `Placement latched` 且 NPZ 进入 `SAFE_STAND` 记为完成，继续观察约 2.5 s 后按 `o` 退出。7 局常规搬运共 16,930 步，TX 看门狗触发和写失败均为 0，各局 GC 为 `[1, 0, 0]`。S5 单独统计。

### 15.1 R7-0 零 PyTorch 离线门禁

- `python -u tests/test_sim2real_deployment.py` 用时 22.379 s，**9/9 PASS**。TC-08 闭环 723 步，落点误差 7.9 cm。TC-11 内置 UDP 双进程 325 步，FSM / Loop p99 为 7.32 / 11.06 ms，TX WD 为 0。
- TC-12 [第 11 项](../tests/test_sim2real_deployment.py#L1083)验证半蹲时暂缓携箱绕障、直立后启用。[第 12 项](../tests/test_sim2real_deployment.py#L1146)验证 3 帧标定及无回退标志。[第 13 项](../tests/test_sim2real_deployment.py#L1171)将心跳设为 10 Hz，第二条指令唤醒发送线程，实测通过 [`< 20 ms` 断言](../tests/test_sim2real_deployment.py#L1190)。测试在覆盖的 `_publish_once` 处计时，未输出具体耗时，无法据此确认 DDS 端到端延迟小于 0.1 ms。
- 原版 `python -u scripts/sim2real/orin_check.py --mode all --ddim_steps 4` 通过。Py3.8 AST 14/14，3 个 ONNX 均为 `opset=16, trt85_safe=True, forbidden=[]`。本机 CPU 的 Tracker p50 / p99 为 1.622 / 3.369 ms，Generator p50 / p99 / max 为 20.62 / 23.75 / 23.83 ms，A* p50 为 1.285 ms，Loop 计算 p50 / p99 为 4.357 / 6.606 ms。

### 15.2 R7-1 S4 原生 DDS 避障搬运

仿真桥 `--preset rot90 --clutter`，五份真值均为 `rot90_clutter`。主控 `--enable_avoidance --move_xy 1.0 -0.6`。01～03 为默认种子 42，04～05 用第 14.2 节的种子 45，与合并前保持一致，均未额外注入 35 ms 规划延迟。状态时间相对 NPZ 首帧，横滚超限均进入 `DAMPING_FAULT`。

| 会话 | 种子 | obs=4 / 搬运步 | 接触子步 | 全程 Loop p99 ms | 搬运 FSM p99 ms | 搬运 Loop p99 / max ms | 搬运 ≥20 ms 步 | 状态或故障 · 时间 s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S4-01 | 42 | 2872/2872 | 0 | 16.722 | 10.487 | 16.509 / 31.033 | 12 | `SAFE_STAND` · 63.186 |
| S4-02 | 42 | 1437/1437 | 0 | 16.696 | 10.750 | 17.022 / 41.024 | 9 | 横滚 -47.1° · 33.811 |
| S4-03 | 42 | 3262/3262 | 0 | 17.530 | 10.957 | 17.757 / 46.115 | 21 | `SAFE_STAND` · 72.052 |
| S4-04 | 45 | 1422/1422 | 506 | 21.798 | 13.221 | 22.766 / 36.614 | 24 | 横滚 -50.0° · 33.813 |
| S4-05 | 45 | 3328/3328 | 4,342 | 20.859 | 12.443 | 21.357 / 42.273 | 43 | 横滚 +47.1° · 72.246 |

**避障与实时性。** 12,321/12,321 个搬运步的 `known_obstacles` 均为 4，主控没有打印 `Box lost`。≥20 ms 共 **109/12,321 步（0.885%）**，其中种子 42 为 42/7,571 步，种子 45 为 67/4,750 步。相对 `acfb69c` 的 123/13,103（0.939%）略降，仍高于 Round 6 的 66/8,208（0.804%）。按每个超时步中耗时最长的分段归类，`compute_ms` 占 102 步，`kin_vis_ms` 占 6 步，`read_ms` 占 1 步。以上计数无法分离 A* 与调度开销。两次种子 45 的搬运段 p99 都超过 20 ms，样本不足以把差异归因于种子。

**抬箱和落点。** 以 20 Hz 只读采样仿真桥渲染共享内存，以箱心首次达到 0.18 m 标记抬箱开始。下表的时刻均使用仿真时钟。最高箱心和落点取桥端真值，横滚由骨盆四元数计算。4 次开始抬箱，其中 3 次越过 0.50 m。01、03、05 从抬箱开始后 2 s 内的最大绝对横滚分别为 4.465°、8.167°、4.393°。发生横滚故障的 3 局，接收端锁存后施加非零 `kp` 的物理步均为 0。

| 会话 | 最高箱心 m | 开始抬箱 s | 首次达到 0.50 m 时横滚 ° | 完成时 XY cm / C2 ° | RX 锁存 s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| S4-01 | 0.7027 | 28.602 | +3.24 | 8.02 / 2.27 | 未锁存 |
| S4-02 | 0.4491 | 33.752 | 未达到 | 未完成 | 35.600 |
| S4-03 | 0.7034 | 32.202 | +1.51 | 9.02 / 6.90 | 未锁存 |
| S4-04 | 0.1478 | 未达到 | 未达到 | 未完成 | 34.576 |
| S4-05 | 0.7578 | 31.852 | +0.21 | 未完成 | 71.344 |

- **02 在抬箱起身时失稳，零杂物接触。** 仿真 34.452 s 骨盆高 0.617 m。34.552 s 箱心高 0.449 m，骨盆已下降至 0.603 m，横滚 −4.57°。34.852 s 骨盆降到 0.191 m，横滚 −30.88°，随后触发 `roll_exceeded(-47.1deg)`。含故障帧的最后 1 s 内 Loop 最大 14.970 ms，故障帧 8.183 ms。[抬箱护栏](../scripts/sim2real/policy_runtime.py#L1196)使用估计高度和 55 步超时，NPZ 未记录 `_lift_stand_complete` 和 `_lift_rise_steps`。仅凭采样真值无法确定是否已切换绕障，建议下轮同时记录门禁、估计高度和绕障目标。
- **04 在抬箱前失稳。** 25.152 s 采到左脚底接触目标箱。31.502 s 骨盆首次低于 0.64 m 时，目标箱已平移 33.89 cm。31.652 s 采到骨盆接触中间桌腿。33.0 s 已累计 46 个杂物接触子步，结束时为 506。最后 1 s 内 Loop 最大 12.882 ms。
- **05 已起身，持箱碰撞后掉箱。** 46.752～51.302 s 间多次采到目标箱接触右桌腿，51.902 s 箱心降至 0.18 m 以下。后续采到右膝、骨盆等接触右桌腿，70.0 s 已累计 4,009 个接触子步，结束时为 4,342。最后 1 s 有 2 步 ≥20 ms，最大 22.071 ms。
- [桥端接触计数](../scripts/sim2real/virtual_g1_sim_bridge.py#L733)每个 2 ms 物理步至多计一次，含故障后到停桥的接触。以上接触部位来自同场景按采样位姿离线重算，只能定位部分接触。总子步数不能直接换算为独立碰撞次数。

### 15.3 R7-2 S2 首按标定与 S1 直行

两局主控均为 `--move_xy 0.90 0.0`。S2 使用 `--preset rot90 --calib_err_rpy_deg 1.30 5.52 0.0`。从无标定文件启动，进入 `GROUND_VERIFY` 约 1 s 后只按一次 `c`，180.854 ms 后收到以下原生回报。

```text
Calibrated gemini335_calib.yaml (rpy=(1.25,5.52,0.00)deg, tilt=0.397deg, h=-5.2mm, inliers=3599, frames=3, fallback=False). [READY] Entered SEARCH_AND_STAND.
```

保存的 roll / pitch 为 1.2473° / 5.5234°，相对注入值偏差 −0.0527° / +0.0034°。从按键前一帧到回报后首帧（索引 183～193）共 11 步，Loop p99 / max 为 9.033 / 9.152 ms，0 步 ≥20 ms。测试后已删除自动生成的 `gemini335_calib.yaml`，再运行 S1 `--preset straight`。

| 会话 | 全程步数 | 全程 FSM / Loop p99 ms | 搬运 FSM / Loop p99 ms | 搬运 ≥20 ms 步 | 进入 SAFE_STAND s | XY cm / C2 ° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S2-01 | 1881 | 9.849 / 17.122 | 10.661 / 17.550 | 7/1479 | 35.121 | 6.78 / 1.63 |
| S1-01 | 1071 | 10.241 / 18.742 | 10.210 / 20.930 | 8/726 | 18.947 | 6.31 / 12.89 |

两次均放箱站立。**S1 搬运段超过 20 ms 预算**，最慢步为索引 684，Loop 34.389 ms，读取、运动学及视觉、FSM 分别耗时 3.142、13.915、17.214 ms。只看全程 p99 会漏掉这一项。

### 15.4 R7-2 降晃对比

**基线。** 用同机、同噪声和 12 ms 动作延迟的原生 DDS 日志重算。合并前 `acfb69c` 按第 14.4 节未跑 S1，故 S1 取 Round 6 [`b1d96ac`](https://github.com/yzm671/sugar-fusion/commit/b1d96ac03ac39d528dd272e36708d361eb64d82b) 5 局中位数，包含跨轮改动。S2、S4 直接对照 [`acfb69c`](https://github.com/yzm671/sugar-fusion/commit/acfb69cc43656811d4cf4f332a86f255ca39a136) 的 1 局和 5 局。每局单独计算再取中位数，S4 站立段仅纳入已完成的局。样本量与完成率有差异，无法单独归因于 [4 ms 步进](../scripts/sim2real/virtual_g1_sim_bridge.py#L770)或 [TX 唤醒](../scripts/sim2real/deploy_g1_onboard.py#L1485)。

**全程 Ankle High-Freq Jitter 和 LowState Age**

| 场景 | 基线 | 局数 前→后 | 踝部抖动 ° 前→后 | 变化 | 基线 Age p99 / 最大 ms | 本轮 Age p99 / 最大 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | b1d96ac | 5→1 | 0.1337 → 0.1254 | −6.2% | 0.00 / 20.01 | 0.00 / 0.00 |
| S2 | acfb69c | 1→1 | 0.1513 → 0.1343 | −11.3% | 0.00 / 0.00 | 0.00 / 0.00 |
| S4 | acfb69c | 5→5 | 0.1696 → 0.1537 | −9.4% | 0.00 / 20.00 | 0.00 / 0.00 |

踝部取双侧踝俯仰关节，按[分析器公式](../scripts/sim2real/analyze_run_npz.py#L49)保留四位小数。S4 本轮逐局为 0.1605°、0.1407°、0.1451°、0.1537°、0.1808°。两版均完成的 01、03，踝部中位数由 0.1678° 降至 0.1528°。Age 的 p99 取逐局 p99 的中位数，最大值取该组所有样本的最大值。基线 S1 共 2 步、S4 共 1 步非零，本轮七局 16,930 步均为 0。

[主控每读到新 DDS 样本就将 Age 置零](../scripts/sim2real/deploy_g1_onboard.py#L1183)，该值只能反映沿用上次状态的时间，无法测量端到端时延。本轮 S1 / S2 的桥端最大发布间隔仍有 14.39 / 16.04 ms。另取 S5 每局 `SIGSTOP` 前 4 s 的入站抓包作独立核对，`LowState` 序号连续。到包间隔 p99 的逐局中位数从 Round 6 的 9.486 ms（10 局）降到 **3.556 ms**（3 局，范围 3.401～5.826 ms）。到包更均匀，仍有个别长间隔。

**分段腿、腰、臂高频抖动和速度**

按 [SDK 下标](../scripts/sim2real/kinematics_np.py#L31)分为腿 0～11、腰 12～14、臂 15～28。用 50 Hz 实测 `q_sdk` 沿时间做二阶差分 `Δ²q = q[t+2] − 2q[t+1] + q[t]`，只取同一连续状态内的三帧。沿用分析器定义，表中 `d2 = std(Δ²q) / 2`，单位为度。`qd RMS = sqrt(mean(qd_sdk²))`，单位为 rad/s，包含主动动作。两项均在各关节组内合并时间和关节维度计算。各列顺序均为 **腿 / 腰 / 臂**。

| 场景 | 阶段 | 局数 前→后 | 基线 d2 ° | 本轮 d2 ° | 基线 qd RMS rad/s | 本轮 qd RMS rad/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | `SAFE_STAND` | 5→1 | 0.0405 / 0.0412 / 0.0240 | 0.0978 / 0.0863 / 0.0442 | 0.1308 / 0.1972 / 0.1306 | 0.3572 / 0.3432 / 0.2586 |
| S1 | `SEARCH_AND_STAND` | 5→1 | 0.0476 / 0.0384 / 0.0477 | 0.0256 / 0.0272 / 0.0437 | 0.1459 / 0.1950 / 0.2381 | 0.1465 / 0.1878 / 0.2789 |
| S1 | `CARRY_ACTIVE` | 5→1 | 0.1140 / 0.0826 / 0.0676 | 0.1058 / 0.0747 / 0.0656 | 0.6073 / 0.3662 / 0.4556 | 0.6252 / 0.3651 / 0.4725 |
| S2 | `SAFE_STAND` | 1→1 | 0.0131 / 0.0266 / 0.0143 | 0.0153 / 0.0090 / 0.0141 | 0.0870 / 0.1732 / 0.1040 | 0.0922 / 0.0650 / 0.1239 |
| S2 | `SEARCH_AND_STAND` | 1→1 | 0.0100 / 0.0120 / 0.0095 | 0.0125 / 0.0103 / 0.0095 | 0.0518 / 0.0642 / 0.0491 | 0.0682 / 0.0575 / 0.0525 |
| S2 | `CARRY_ACTIVE` | 1→1 | 0.1200 / 0.0898 / 0.0746 | 0.1073 / 0.0761 / 0.0644 | 0.5981 / 0.3850 / 0.4434 | 0.5349 / 0.3207 / 0.4051 |
| S4 | `SAFE_STAND` | 4→2 | 0.0995 / 0.0673 / 0.0460 | 0.0162 / 0.0188 / 0.0146 | 0.3288 / 0.2496 / 0.2361 | 0.1037 / 0.1047 / 0.1145 |
| S4 | `SEARCH_AND_STAND` | 5→5 | 0.0236 / 0.0281 / 0.0234 | 0.0232 / 0.0257 / 0.0236 | 0.1181 / 0.1481 / 0.1742 | 0.1189 / 0.1432 / 0.1823 |
| S4 | `CARRY_ACTIVE` | 5→5 | 0.1266 / 0.0892 / 0.0700 | 0.1206 / 0.0973 / 0.0778 | 0.5847 / 0.3879 / 0.4115 | 0.5466 / 0.3671 / 0.3995 |

- **S1 的站立抖动集中在过渡中段。** 六局 `SAFE_STAND` 均为 126 帧。以站立首帧为 0，本轮按每 25 帧分窗，前 125 帧腿部 d2 依次为 0.0293°、**0.1721°**、0.1203°、0.0675°、0.0056°。第 25～49 帧（约 0.5～1.0 s）腰部 d2 也升到 0.1643°，同期 20 Hz 采样的骨盆俯仰范围为 −0.265°～+5.109°。整个站立段 Loop 最大 18.505 ms，未见超时。最后半秒腿、腰指标已经回落，**整段未复现第 14.3 节的 4～6 倍降幅**。
- S2 搬运时三组 d2 和 qd RMS 均下降。S4 搬运时腿部 d2 下降，腰和臂 d2 升高。S4 站立段的统计从 4 局变成 2 局，不能外推至失败局或实机。

### 15.5 R7-3 S5 暂停恢复双向抓包

进入 `CARRY_ACTIVE` 后向主控发 `SIGSTOP`，约 1.2 s 后发 `SIGCONT`，恢复后持续抓包至少 5 s。每次暂停前最后一条指令的最大 `kp` 约为 99.10。仿真桥持续发布 `LowState`，暂停期间没有 `LowCmd`。三次发送线程快照均位于 `_tx_wake_evt.wait`，这次快抽覆盖了改动的等待路径，未命中序列化或底层写入。

| 会话 | 暂停 ms | 每端全程 LowCmd | 恢复至首包 TX / RX ms | 恢复后 kp>0 / 总包 TX · RX | RX 锁存仿真 s | 锁存后非零 kp 步 / 物理步 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S5-01 | 1200.426 | 1044 | 1.794 / 1.839 | 0/503 · 0/503 | 6.818 | 0/3,007 |
| S5-02 | 1200.608 | 1051 | 1.008 / 1.029 | 0/503 · 0/503 | 7.088 | 0/2,912 |
| S5-03 | 1200.634 | 1047 | 0.924 / 0.971 | 0/503 · 0/503 | 6.488 | 0/3,087 |

- 回环出站和入站独立抓包，每端全程均为 3,142 条 `LowCmd`，按 RTPS 写入者、序号、载荷逐条一致。无缺号、重复或抓包丢弃，SDK IDL 解码、CRC 及 29 关节原始字段交叉校验通过。恢复后两端各 1,509 条，从第一条到末条均为 `kp=0, kd=8.0`。
- 三次均按预期进入 `lowcmd_watchdog_latched`，TX WD 各 1 次，写失败均为 0。三份 `summary_json` 均为 `rx_watchdog_latched=true`、`rx_rejected_stale_kp_cmds=0`、`rx_post_latch_applied_nonzero_kp_steps=0`。表中锁存时间取 `rx_watchdog_latch_sim_t`，物理步分母按 `(sim_sec − rx_watchdog_latch_sim_t) / 0.002` 计算。第 2 次暂停期间的辅助采样未返回局部变量，三局判据均采用双向抓包及桥端最终统计。

### 15.6 合并前对照记录（`acfb69c`，独立于本轮 10 局）

同日、同一隔离环境先完成原第 14.4 节的 6 局。离线 9/9 通过（22.433 s，含 TC-12 第 11、12 项）。原版 `orin_check` 通过，Tracker、Generator、Loop 计算 p99 分别为 3.600、27.92、13.946 ms。六局 TX WD 和写失败均为 0。下列结果仅作降晃改动前的对照。

| 会话 | 种子 | obs=4 / 搬运步 | 接触子步 | 全程 Loop p99 ms | 搬运 FSM p99 ms | 搬运 Loop p99 / max ms | 搬运 ≥20 ms 步 | 状态或故障 · 时间 s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S4-01 | 42 | 2892/2892 | 0 | 17.728 | 11.090 | 17.503 / 31.760 | 15 | `SAFE_STAND` · 63.605 |
| S4-02 | 42 | 1789/1789 | 483 | 15.880 | 12.062 | 16.486 / 45.962 | 6 | 横滚 -48.7° · 41.911 |
| S4-03 | 42 | 2725/2725 | 0 | 16.234 | 10.688 | 16.838 / 32.376 | 15 | `SAFE_STAND` · 59.917 |
| S4-04 | 45 | 2722/2722 | 0 | 23.386 | 14.112 | 23.512 / 64.093 | 63 | `SAFE_STAND` · 61.389 |
| S4-05 | 45 | 2975/2975 | 0 | 18.493 | 11.981 | 18.897 / 32.772 | 24 | `SAFE_STAND` · 65.372 |

S4 合并前 4/5 完成，3/5 同时满足单局条件。02 在举箱前失稳，箱心最高 0.1504 m。其余 4 局起身均越过 0.50 m，按 01、03、04、05 排列，落点 XY cm / C2 ° 分别为 20.92 / 4.62、5.14 / 3.31、22.00 / 2.70、18.05 / 5.64。S2 首按 `c` 成功，`frames=3, fallback=False`，标定窗口 18 步中 1 步 ≥20 ms。全程 / 搬运段 Loop p99 为 13.471 / 12.901 ms，31.595 s 进入 `SAFE_STAND`，落点 4.08 cm / 4.28°。标定文件已清理。

### 15.7 d011142 独立复测

> 2026-12-27 19:34:08–19:40:45（北京时间），[`d011142`](https://github.com/yzm671/sugar-fusion/commit/d011142fb3ad5c8c38a986e54f24ae917dfa5272)。本批 10 局与第 15.1～15.6 节分开统计。**S4 仍未通过整体验收**，两局完成，只有 03 同时达到全部指标。S1、S2 完成，S5 三次恢复后均无 `kp>0` 漏包。新版对照见第 17 节。

沿用第 15 节环境和参数。i5-10210U 4 核、WSL2 Ubuntu 22.04.5、Python 3.10.12，`torch / torchvision / torchaudio` 均不可导入。真实 `unitree_sdk2py 1.0.1 + cyclonedds 0.10.2`，MuJoCo 3.5.0，ONNX Runtime 1.22.0 CPU。81 次电源采样均为插电最佳性能，结束已还原。独立检出，未改源码，使用内置 `box_spec.json`，无手工资产和外部 DDS 适配。

无窗口串行双进程，仅启用 `lo`。桥端 `--transport dds --no_stl --noise_scale 1.0 --action_delay_ms 12.0`，主控 `--lowlevel_transport dds --camera_source shm --ddim_steps 4`，双方 `--dds_domain_id 1 --dds_interface lo`。本版桥端每 4 ms 调整实时节拍，每 2 ms 发布 LowState，主控保留 `_tx_wake_evt` 即时唤醒。离线门禁 OMP / MKL 为 2，独立仿真的 OMP、MKL、OpenBLAS 均为 1 线程。逐局执行 `analyze_run_npz.py <run.npz> --sim_truth <summary_json>` 及 `--json`，复算 20 份输出逐字节一致。全程按分析器口径，搬运段仅取 `CARRY_ACTIVE`。状态时间从 NPZ 首步起算，成功须有 `Placement latched` 和 `SAFE_STAND`，观察 2.5 s 后按 `o` 结束。

#### 15.7.1 R7-0 离线门禁

- `python tests/test_sim2real_deployment.py` **9/9 PASS**（22.315 s，无跳过）。TC-11 内部 UDP 测试 325 步，FSM / Loop p99 为 15.15 / 21.15 ms，TX WD=0。TC-12 第 11～13 项依次覆盖抬箱护栏、3 帧标定元数据和即时 TX 唤醒。第 13 项用 10 Hz 保活及模拟发布回调，代码实际断言唤醒耗时 < 20 ms。
- 原版 `python scripts/sim2real/orin_check.py --mode all --ddim_steps 4` **PASS**，Py3.8 AST 14/14，3 个 ONNX 均为 opset 16，`trt85_safe=True`。CPU Tracker p50 / p99 为 1.851 / 3.246 ms，Generator p50 / p99 / max 为 18.96 / 20.05 / 20.09 ms，A* p50 为 1.237 ms，Loop Compute p50 / p99 为 4.200 / 6.542 ms。

#### 15.7.2 R7-1 S4 避障搬运

桥端 `--preset rot90 --clutter`，主控 `--enable_avoidance --move_xy 1.0 -0.6`。`obs == 4` 覆盖 10,309/10,309 个搬运步。2/5 零杂物接触，2/5 搬运段 Loop p99 < 20 ms，2/5 进入 `SAFE_STAND`，**1/5 同时满足全部条件**。单局搬运 Loop p99 中位数 21.601 ms，≥20 ms 共 129/10,309 步（1.25%），其中 `read_ms / kin_vis_ms / compute_ms` 为三项中最大值的步数依次为 2 / 12 / 115。

| 会话 | 种子 | obs=4 / 搬运步 | 接触子步 | 最高箱心 m | 全程 Loop / 搬运 FSM p99 ms | 搬运 Loop p99 / max ms | ≥20 ms 步 | 状态或故障 · s | 落点 cm / C2 ° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S4-01 | 42 | 1935/1935 | 2,365 | 0.1678 | 21.923 / 15.049 | 22.050 / 34.398 | 34 | 横滚 +60.1° · 43.86 | 未完成 |
| S4-02 | 42 | 1438/1438 | 637 | 0.2151 | 22.879 / 14.920 | 23.782 / 31.249 | 34 | 横滚 -46.1° · 36.80 | 未完成 |
| S4-03 | 42 | 2891/2891 | 0 | 0.7183 | 17.293 / 11.672 | 17.835 / 46.825 | 17 | `SAFE_STAND` · 63.50 | 11.19 / 2.35 |
| S4-04 | 45 | 1253/1253 | 430 | 0.1527 | 18.053 / 10.802 | 17.641 / 32.932 | 6 | 横滚 -46.3° · 31.30 | 未完成 |
| S4-05 | 45 | 2792/2792 | 0 | 0.7161 | 20.875 / 13.382 | 21.601 / 40.967 | 38 | `SAFE_STAND` · 61.46 | 21.17 / 9.37 |

- 01、04 的箱心均未到 0.18 m。02 短暂升至 0.2151 m，故障前已回落。三局分别在横滚 +60.1°、−46.1°、−46.3° 时触发保护（按 01、02、04 排列）。最后 1 s 的搬运 Loop 最大值依次为 12.304、9.516、14.499 ms，未见同时超时。
- 只读相机姿态缓冲区按 20 Hz 离线回放，01 最早见右髋和右膝接触桌腿，02 见右肩接触桌腿、箱子接触蓝色障碍，04 见左髋接触蓝色障碍。表中接触子步来自 500 Hz 仿真桥全程统计，包含保护后时段。回放仅定位接触时序，无法单独判定翻倒原因。
- 03、05 真正抬箱至直立，从箱心越过 0.18 m 至骨盆 ≥0.68 m 且箱心 ≥0.56 m 的采样窗口内，绝对横滚峰值为 3.520°、3.795°。05 的搬运 p99 仍超预算。旧版无门禁列，不能用这两次成功推断每次门禁都能正确放行。

#### 15.7.3 R7-2 标定与降晃

| 会话 | 总步数 | 全程 FSM / Loop p99 ms | 搬运 FSM / Loop p99 ms | ≥20 ms / 搬运步 | 踝抖动 ° | Age p99 / max ms | 状态或故障 · s | 落点 cm / C2 ° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S2-01 | 1695 | 8.643 / 15.029 | 8.909 / 15.480 | 6/1295 | 0.1433 | 0.000 / 0.000 | `SAFE_STAND` · 31.41 | 8.27 / 0.43 |
| S1-01 | 1057 | 10.731 / 17.513 | 11.402 / 18.776 | 3/715 | 0.1155 | 0.000 / 0.000 | `SAFE_STAND` · 18.61 | 10.51 / 6.75 |

S1 使用 `straight`，S2 使用 `rot90`，主控均为 `--move_xy 0.90 0.0`。S2 注入 `--calib_err_rpy_deg 1.30 5.52 0.0`，只按一次 `c`。原生日志 `rpy=(1.31,5.55,0.00)deg, tilt=0.286deg, h=-1.9mm, inliers=3710, frames=3, fallback=False`。保存值为 +1.3098° / +5.5484°，偏差 +0.0098° / +0.0284°。按键到日志约 198.8 ms，包含两端的 12 步窗口 Loop 最大 10.208 ms，≥20 ms 为 0 步。搬运段 6 个慢步集中在 31.00～31.38 s，峰值 43.297 ms。已清理 `gemini335_calib.yaml`。

7 局 14,821 步中，LowState Age 非零 0 步，最大值 0.000 ms。TX WD / 写失败合计 0 / 0。三局横滚保护后桥端均记录 RX 锁存，锁存后施加非零 kp 的步数均为 0。主控监测到新帧即记 Age=0，这一指标只反映是否复用旧状态。另取 S5 暂停前 4 s 入站包，LowState 到包间隔 p99 的逐局中位数从 Round 6 的 9.486 ms（10 局）降至 3.637 ms（3 局）。

| 场景 | 基线 | 局数 | 全程踝抖动 ° | 相对变化 | 基线 Age p99 / max ms | 本次 Age p99 / max ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | `b1d96ac` | 5→1 | 0.1337 → 0.1155 | -13.6% | 0.000 / 20.010 | 0.000 / 0.000 |
| S2 | `acfb69c` | 1→1 | 0.1513 → 0.1433 | -5.3% | 0.000 / 0.000 | 0.000 / 0.000 |
| S4 | `acfb69c` | 5→5 | 0.1696 → 0.1648 | -2.8% | 0.000 / 19.999 | 0.000 / 0.000 |

沿用第 15.4 节同机原始日志。`acfb69c` 无 S1，故 S1 取 Round 6，包含其他版本差异。表中先按局计算，再取中位数，Age 最大值取各局最大。分段按**腿 / 腰 / 臂**排列，分别为 SDK 关节 0～11、12～14、15～28。`d2 = degrees(std(Δ²q)) / 2`，只用连续同状态三帧，`qd RMS = sqrt(mean(qd²))`。全程 Ankle High-Freq Jitter 使用双踝俯仰关节 4、10。

| 场景 | 状态 | 局数 | 基线 d2 ° | 本次 d2 ° | 基线 qd RMS rad/s | 本次 qd RMS rad/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | `SAFE_STAND` | 5→1 | 0.0405 / 0.0412 / 0.0240 | 0.0170 / 0.0103 / 0.0135 | 0.1308 / 0.1972 / 0.1306 | 0.1066 / 0.0839 / 0.1653 |
| S1 | `SEARCH_AND_STAND` | 5→1 | 0.0476 / 0.0384 / 0.0477 | 0.0272 / 0.0312 / 0.0268 | 0.1459 / 0.1950 / 0.2381 | 0.1423 / 0.1833 / 0.2326 |
| S1 | `CARRY_ACTIVE` | 5→1 | 0.1140 / 0.0826 / 0.0676 | 0.1076 / 0.0755 / 0.0689 | 0.6073 / 0.3662 / 0.4556 | 0.6466 / 0.3615 / 0.4869 |
| S2 | `SAFE_STAND` | 1→1 | 0.0131 / 0.0266 / 0.0143 | 0.0227 / 0.0148 / 0.0203 | 0.0870 / 0.1732 / 0.1040 | 0.1069 / 0.0748 / 0.1349 |
| S2 | `SEARCH_AND_STAND` | 1→1 | 0.0100 / 0.0120 / 0.0095 | 0.0103 / 0.0095 / 0.0087 | 0.0518 / 0.0642 / 0.0491 | 0.0540 / 0.0501 / 0.0445 |
| S2 | `CARRY_ACTIVE` | 1→1 | 0.1200 / 0.0898 / 0.0746 | 0.1189 / 0.0830 / 0.0703 | 0.5981 / 0.3850 / 0.4434 | 0.5820 / 0.3503 / 0.4335 |
| S4 | `SAFE_STAND` | 4→2 | 0.0995 / 0.0673 / 0.0460 | 0.0165 / 0.0141 / 0.0162 | 0.3288 / 0.2496 / 0.2361 | 0.0894 / 0.0891 / 0.1221 |
| S4 | `SEARCH_AND_STAND` | 5→5 | 0.0236 / 0.0281 / 0.0234 | 0.0217 / 0.0241 / 0.0214 | 0.1181 / 0.1481 / 0.1742 | 0.1079 / 0.1329 / 0.1760 |
| S4 | `CARRY_ACTIVE` | 5→5 | 0.1266 / 0.0892 / 0.0700 | 0.1376 / 0.0954 / 0.0732 | 0.5847 / 0.3879 / 0.4115 | 0.5879 / 0.4223 / 0.4386 |

三个场景全程踝部抖动均下降。S4 搬运段腿、腰、臂 d2 与 qd RMS 均高于基线，S2 站定后腿和臂的 d2 也有上升。`SAFE_STAND` 仅统计到达该状态的局，速度 RMS 同时包含主动动作。样本数和成功轨迹不同，尚不能判定所有阶段都更平稳。

#### 15.7.4 R7-3 S5 暂停恢复

| 会话 | 暂停 ms | TX WD | 每端全程指令 | 恢复首包出 / 入 ms | 恢复后 kp>0 出 / 入 | 锁存仿真 s | 锁存后非零 kp 物理步 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S5-01 | 1200.170 | 2 | 1054 | 1.313 / 1.350 | 0/504 · 0/504 | 6.788 | 0/3,131 |
| S5-02 | 1200.585 | 2 | 1049 | 1.026 / 1.065 | 0/504 · 0/504 | 7.098 | 0/3,124 |
| S5-03 | 1200.583 | 1 | 1045 | 0.855 / 0.896 | 0/503 · 0/503 | 6.756 | 0/3,144 |

- `CARRY_ACTIVE` 后对主控 `SIGSTOP / SIGCONT`，暂停时三次均采到 `_tx_loop` 在等待事件，暂停前末包最大 `kp=99.10`，暂停时无 LowCmd。回环独立出站、入站各捕获 3,148 条指令，RTPS 写入者、序号和载荷逐包相同，无缺号、重复或抓包丢弃。SDK IDL、CRC 和原始字节复核 29 关节，恢复后持续观察至少 5 s，**每端 0/1,511 条 `kp>0`**，所有恢复后指令均为 `kp=0, kd=8.0`。
- 3/3 进入 `lowcmd_watchdog_latched`，写失败 0。TX WD 计数为 2、2、1，旧命令超时检查可重复计数。三份 `summary_json` 均为 `rx_watchdog_latched=true`、`rx_rejected_stale_kp_cmds=0`、`rx_post_latch_applied_nonzero_kp_steps=0`，表中时间为 `rx_watchdog_latch_sim_t`。锁存至结束共 0/9,399 步施加非零 kp（按 2 ms 物理步折算分母）。

实机 R1～R6、B1～B3 及 Orin NX `trtexec` FP16 仍为 **`PENDING_REAL`**。

---

## 16. Round 8 开发机审核、100 Hz 错峰桥端降载与抬箱直立门禁加固（2026-12-27）

> 对应审核对象：远程 Ubuntu 22.04 WSL2（`i5-10210U` 4 核、插电最佳性能、真实 `unitree_sdk2py 1.0.1` + `cyclonedds 0.10.2`、零 PyTorch、`--no_stl --noise_scale 1.0 --action_delay_ms 12.0`）在 `commit a169d46` 提交的 Section 15（Round 7 `acfb69c` 6 局对照 + Round 7b `d011142` 10 局原生 DDS 实测）。

### 16.1 Round 7 / 7b 远程对照审核（关键 A/B 结论）

- **已收口项目（`d011142`）**：
  - **`R7-0` 离线门禁 (`PASS`)**：9/9 通过（`22.379 s`，含 `TC-12` 第 11～13 项），原版 `orin_check` 通过（`tracker p99 = 3.369 ms`、`generator p99/max = 23.75 / 23.83 ms`、`astar p50 = 1.285 ms`、`loop_compute p99 = 6.606 ms`）。
  - **`R7-2` S2 标定 (`PASS`)**：首按 `c` 一次成功，原生日志清晰输出 `frames=3, fallback=False`，保存误差 `-0.0527° / +0.0034°`，落点 **`6.78 cm / 1.63°`**。
  - **`R7-3` S5 暂停恢复 (`PASS`, 3/3)**：加入 `_tx_wake_evt` 即时唤醒后，3/3 恢复双向 **`0/1,509` 条 `kp>0` 漏包**，锁存后 **`0/9,006`** 个物理步施加非零增益。
  - **降晃方向成立**：`LowState` 入站到包间隔 p99 从 `9.486 ms` 降至 **`3.556 ms`**，S1 / S2 / S4 全程踝部高频抖动分别下降 **`-6.2% / -11.3% / -9.4%`**（`0.1254° / 0.1343° / 0.1537°`），7 局 16,930 步 `LowState Age` 均为 `0.00 ms`。
- **关键 A/B 根因暴露（为何 `acfb69c` 上 S4 达 `4/5`，而 `d011142` 反降为 `2/5` 且 S1 `Loop p99` 反升至 `20.930 ms`）**：
  1. **4 核 CPU 下 500 Hz DDS `LowState` + 250 Hz 唤醒争用**：`d011142` 将仿真桥 `time.sleep` 从 `step_idx % 10 == 0`（50 Hz）提频至 `step_idx % 2 == 0`（250 Hz），同时保留每 2 ms（500 Hz）发布一次 DDS `LowState`。在 4 核 WSL2 上，500 Hz DDS 序列化与主控 RX 线程唤醒被彻底铺开并与 50 Hz Tracker / Generator / 20 Hz 渲染抢核，导致 `S2` 搬运 `Loop p99` 由 `12.901 ms`（`acfb69c`）涨至 `17.550 ms`（`d011142`），`S1` 搬运 `Loop p99` 涨至 `20.930 ms`，`S4` 通过率从 **`4/5`**（`acfb69c`，含 `seed=45` 2/2 零碰撞完成）跌至 **`2/5`**。
  2. **`S4-02` 抬箱直立门禁在半起身中段过早放行**：Section 15.2 实测 `S4-02` 零杂物接触、最后 1 s `Loop max = 14.970 ms`，但在 `t=34.452~34.552 s` 骨盆仅升至 `0.617 m`、箱心仅 `0.449 m`（躯干仍前倾 ~20°）时触碰旧门槛（`0.62 m / 0.44 m`）提前失稳横滚（`-47.1°`），且旧版 `run.npz` 尚未记录 `_lift_stand_complete` / `_lift_rise_steps` / 估计箱高 / 绕障目标，无法逐帧复盘。

### 16.2 Round 8 修复清单（已合入代码）

| 编号 | 对应问题 | Round 8 修复内容（已合入代码） |
| :--- | :--- | :--- |
| **F8-1** | 4 核 CPU 上 500 Hz DDS `LowState` + 250 Hz 桥端唤醒造成抢核（`S1 Loop p99 = 20.930 ms`、`S2 Loop p99` 由 `12.90 -> 17.55 ms`、`S4` 由 `4/5 -> 2/5`） | **`scripts/sim2real/virtual_g1_sim_bridge.py`**：保持 500 Hz 物理仿真与 500 Hz `LowCmd` 轮询不变，将 `LowState` 发布与实时节拍统一改为 **100 Hz 错峰对齐（`step_idx % 5 == 0`，每 10 ms 一次）**——在 5 个物理子步完成后**立即**发布最新 `LowState`、随后进入 ~8.5 ms 休眠：<br>1. 相比 500 Hz 削减 **80%** DDS 序列化与主控 RX 唤醒开销，同时仍为 50 Hz 控制器的 2× 刷新率；<br>2. 消除旧版“先睡完再发旧状态”的发布等待，并让主控 ONNX Tracker 在仿真桥休眠窗口内错峰执行，大幅缓解 4 核争用。<br>3. 完整保留 `deploy_g1_onboard.py` 中已验证通过（S5 3/3）的 `_tx_wake_evt` 即时 TX 唤醒（真机 Orin NX 同样直接受益）。 |
| **F8-2** | `S4-02` 在 `pelvis_z=0.617 m / box_z=0.449 m` 半起身阶段失稳横滚，且 `run.npz` 缺少抬箱门禁与绕障审计列（响应 Section 15.2 建议） | 1. **`scripts/sim2real/policy_runtime.py`**：将 `_lift_stand_complete` 直立门槛由 `pelvis_z >= 0.62 m, est_obj_z >= rest_z + 0.30 m (0.44 m)`（保底 55 步）抬高至 **`pelvis_z_m >= 0.68 m` 且 `est_obj_z_m >= rest_obj_z_m + 0.42 m (0.56 m)`**（保底 **`75` 步 / `1.5 s`**），确保彻底站直后再切入携箱绕障；同时暴露 `last_nav_detouring` 与 `last_nav_target_b`。<br>2. **`scripts/sim2real/deploy_g1_onboard.py`**：在 `run.npz` 中新增 6 列逐帧审计字段：`lift_stand_complete (int8)`、`lift_rise_steps (int16)`、`est_obj_z_m (float32)`、`pelvis_z_m (float32)`、`nav_detouring (int8)`、`nav_target_b (float32, (N,2))`。<br>3. **`tests/test_sim2real_deployment.py` (`TC-12` 第 11 项)**：新增 `S4-02` 半起身点位回归断言（`pelvis_z=0.62 m, est_obj_z=0.45 m` 必须保持 `_lift_stand_complete == False` 且 `det_mid == False`，直至 `0.70 m / 0.60 m` 方才放行）。 |

### 16.3 Round 8 本地验收数据（Windows 11, CPU ONNX, `--no_stl`, 单线程 OMP/MKL/OpenBLAS）

- **6/6 自动化测试套件全过**（Suite 1~3 经 `sitecustomize.py` 严格屏蔽 `torch / sugar_rl / sugar_il`）：
  - `tests/test_sim2real_deployment.py`：**9/9 PASS**（`28.462 s`；`TC-08` `695` 步锁定 `err = 13.4 cm`；`TC-10` 标定 `res_tilt = 0.002°`；`TC-11` 双进程 `325` 步 `fsm_p99 = 5.05 ms`、`loop_p99 = 8.50 ms`、`wd = 0`；`TC-12` 全部 13 项含 `S4-02` 半起身点位锁止回归通过）
  - `scripts/sim2real/orin_check.py --mode all --ddim_steps 4`：**PASS**（`Py3.8 AST: checked=14 ok=True`，3/3 `opset=16, trt85_safe=True`，`tracker p50/p99 = 1.860 / 2.466 ms`，`generator p50/p99/max = 18.51 / 23.90 / 24.13 ms`，`astar p50 = 1.149 ms`，`loop_compute p50/p99 = 3.956 / 6.657 ms`）
  - `scripts/sim2real/build_g1_runner_bundle.py`：**PASS**（`23 files | 53.45 MiB | SHA256=6b3144c9...`）
  - `test_gemini335_onboard_perception.py`、`test_v35_omni_upgrade.py`、`test_mujoco_sim2sim.py`：**3/3 PASS**
- **本地双进程 S1（`straight`, seed=42, UDP+LIO+SHM, `noise_scale=1.0`, `action_delay_ms=12.0`）**：
  - 顺利进入 `SAFE_STAND`（并稳定站立 `350` 步 / `7.0 s`），落点 **`6.27 cm / 5.82°`**，`max_obj_z = 0.693 m`，`min_pz_active = 0.444 m`；
  - `FSM p50/p99 = 3.53 / 10.38 ms`，`Loop p50 = 5.75 ms`，`TX WD = 0/0`，`GC = [3, 0, 0]`；`SAFE_STAND` 腿/腰/臂高频抖动 `d2 = 0.0615° / 0.0458° / 0.0339°`；
  - 新版抬箱门禁核验：`lift_stand_complete` 在 `idx=517`（`rise_steps = 43`、`pelvis_z_m = 0.682 m`、`est_obj_z_m = 0.638 m`）真正直立后才放行。
- **本地双进程 S4（`rot90_clutter`, seed=43, UDP+LIO+SHM, `noise_scale=1.0`, `action_delay_ms=12.0`, `--enable_avoidance --move_xy 1.0 -0.6`）**：
  - 状态机：`PRE_HANGING -> GROUND_VERIFY -> SEARCH_AND_STAND -> CARRY_ACTIVE -> SAFE_STAND`（`3,694` 步 / `73.98 s`，稳定站立 `522` 步 / `10.44 s`）；
  - **实时性大幅提升**：`FSM p50/p99/max = 3.17 / 5.71 / 13.72 ms`（全程 0 步 ≥ 14 ms），**`Full Loop p50/p99 = 4.87 / 9.28 ms`**（较 Round 7 的 `7.35 / 14.11 ms` 降幅 **`-34%`**），**搬运段 `Loop p99 = 8.86 ms`**（≥20 ms 仅 `3/2,879` 步 = `0.10%`），`TX WD = 0/0`，`GC = [3, 0, 0]`；
  - **避障与落点**：`Confirmed World Obstacles = 4`，**`clutter_contact_substeps = 0`**，**`final_err = 8.20 cm`**，**`c2_err = 0.84°`**，`max_obj_z = 0.711 m`，`min_pz_active = 0.442 m`；
  - **6 项 NPZ 新审计字段全通过**：`keys_ok = True`，`lift_stand_complete` 在 `idx=1376`（`rise_steps = 44`、**`pelvis_z_m = 0.681 m`**、**`est_obj_z_m = 0.629 m`**）直立后放行，`nav_detouring` 活跃步数 `1,295`。
  - *注*：Windows 11 默认 `15.6 ms` 系统时钟粒度下，10 ms 休眠偶发过睡导致本地 UDP `LowState Age p99 = 6.55~7.76 ms`；Linux（WSL2 Ubuntu / Orin NX）`clock_nanosleep` 精度 `< 0.05 ms`，100 Hz 发布可稳定在每 20 ms 控制拍提供 2 帧新 `LowState`，请以远程原生 DDS 实测为准。

### 16.4 Round 8 远程主机极简收口复测清单（请追加至 Section 17，勿改动 Section 1~16）

> `R7-2 (S2)` 与 `R7-3 (S5)` 已在 `d011142` 全量通过（本次未改标定与 TX 唤醒核心逻辑），本轮仅需验证离线门禁 + **S4 完整收口** + **S1 延迟回落复核**（共 6~7 局即可）：

| 编号 | 复测项 | 核心验收指标 | 状态 |
| :--- | :--- | :--- | :--- |
| **R8-0** | 零 PyTorch 离线门禁 (`TC-01~TC-12` + `orin_check.py --mode all --ddim_steps 4`) | `9/9 PASS`（含 `TC-12` 第 11 项 `S4-02` 半起身锁止回归）+ 原版 `orin_check` 通过 | 必测 |
| **R8-1** | **S4 `rot90_clutter` 原生 DDS（3~5 局，覆盖 seed 42 与 45）** | 核对 `obs == 4`、`clutter_contact_substeps == 0`、**搬运段 `Loop p99 < 20 ms`**（确认 100 Hz 错峰桥端回血 4 核余量）、**起身零翻倒**并进入 `SAFE_STAND`；直接用 `run.npz` 新增列（`lift_stand_complete / lift_rise_steps / pelvis_z_m / est_obj_z_m / nav_detouring`）核对首次放行时是否已直立（`>= 0.68 m / 0.56 m`） | 必测（F8-1 + F8-2 收口） |
| **R8-2** | **S1 `straight` 原生 DDS（1~2 局）** | 核对搬运段 `Loop p99` 由 `d011142` 的 `20.930 ms` 回落至 **`< 15~16 ms`**、`LowState Age == 0`、维持低踝部抖动并 `SAFE_STAND` | 必测（F8-1 延迟回落确认） |
| **实机/Orin** | `R1~R6`、`B1~B3`、Jetson Orin NX `trtexec` FP16 引擎编译 | 保持 **`PENDING_REAL`** | `PENDING_REAL` |

---

## 17. Round 8 原生 DDS 复测

> 2026-12-27 19:41:57–19:47:42（北京时间），[`51e1c65`](https://github.com/yzm671/sugar-fusion/commit/51e1c651f99923f7d857fa41207082e763f1a53d)，按第 16.4 节执行。**离线门禁通过，S4 未通过综合验收，S1 延迟未达标。** S4 进入 `SAFE_STAND` 的局数由本次对照的 2/5 增至 3/5，两版均仅 1/5 同时满足全部指标。S4-01 出现箱体高度估计失真，主控判定已举起，仿真箱心最高仅 0.2204 m。

| S4 版本 | 全段 obs=4 | 零接触 | 接触子步合计 | SAFE_STAND | 搬运 p99 < 20 ms | 全部达标 | 搬运 p99 中位 ms | ≥20 ms 步占比 | 踝抖动 ° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d011142` | 5/5 | 2/5 | 3,432 | 2/5 | 2/5 | 1/5 | 21.601 | 1.25% | 0.1648 |
| `51e1c65` | 5/5 | 4/5 | 577 | 3/5 | 2/5 | 1/5 | 20.023 | 1.18% | 0.1878 |

第 15.7 节和本节为同机前后两批独立运行，S4 按 `42 / 42 / 42 / 45 / 45` 固定种子顺序。每批独立检出对应提交，环境、模型、内置箱体规格和启动参数一致。新版采用 500 Hz 物理步与 100 Hz LowState 发布。71 次采样均为插电最佳性能，运行后已还原。7 局均用真实 DDS、域 1、仅 `lo`，无窗口、零 PyTorch、无适配脚本。每局保存 NPZ、仿真真值及分析器 Markdown / JSON，14 份输出复算一致。表内步数及分位数沿用第 15.7 节口径。

### 17.1 R8-0 离线门禁

- `python tests/test_sim2real_deployment.py` **9/9 PASS**（23.049 s，无跳过）。TC-11 内部 UDP 测试 325 步，FSM / Loop p99 为 8.46 / 13.37 ms，TX WD=0。TC-12 第 11 项覆盖半起身点位，`0.62 / 0.45 m` 时保持锁止且不绕行，`0.70 / 0.60 m` 时放行。第 12、13 项也通过。
- 原版 `python scripts/sim2real/orin_check.py --mode all --ddim_steps 4` **PASS**，Py3.8 AST 14/14，3 个 ONNX 均为 opset 16，`trt85_safe=True`。CPU Tracker p50 / p99 为 2.620 / 5.137 ms，Generator p50 / p99 / max 为 34.87 / 38.92 / 39.02 ms，A* p50 为 1.618 ms，Loop Compute p50 / p99 为 4.603 / 6.743 ms。本次独立运行的 Generator p99 高于第 15.7 节的 20.05 ms，单次结果不足以归因于桥端频率。

### 17.2 R8-1 S4 完成率与耗时

桥端 `--preset rot90 --clutter --no_stl --noise_scale 1.0 --action_delay_ms 12.0`，主控 `--enable_avoidance --move_xy 1.0 -0.6`。`obs == 4` 覆盖 10,445/10,445 个搬运步。4/5 零杂物接触，2/5 搬运段 Loop p99 < 20 ms，3/5 进入 `SAFE_STAND`，**1/5 同时满足全部条件**。单局搬运 Loop p99 中位数 20.023 ms，≥20 ms 共 123/10,445 步（1.18%），其中 `read_ms / kin_vis_ms / compute_ms` 为三项中最大值的步数依次为 0 / 22 / 101。

| 会话 | 种子 | obs=4 / 搬运步 | 接触子步 | 最高箱心 m | 全程 Loop / 搬运 FSM p99 ms | 搬运 Loop p99 / max ms | ≥20 ms 步 | 状态或故障 · s | 落点 cm / C2 ° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S4-01 | 42 | 2007/2007 | 577 | 0.2204 | 21.149 / 13.113 | 19.793 / 36.294 | 19 | 俯仰 -36.2° · 45.70 | 未完成 |
| S4-02 | 42 | 2698/2698 | 0 | 0.7101 | 13.997 / 8.967 | 14.706 / 38.381 | 8 | `SAFE_STAND` · 59.17 | 11.17 / 5.90 |
| S4-03 | 42 | 2639/2639 | 0 | 0.7126 | 19.489 / 12.152 | 20.023 / 45.086 | 27 | `SAFE_STAND` · 60.59 | 16.59 / 8.83 |
| S4-04 | 45 | 365/365 | 0 | 0.1400 | 33.269 / 23.356 | 37.911 / 61.392 | 36 | 横滚 -46.7° · 13.00 | 未完成 |
| S4-05 | 45 | 2736/2736 | 0 | 0.7070 | 20.093 / 11.975 | 20.650 / 33.271 | 33 | `SAFE_STAND` · 60.25 | 7.36 / 2.40 |

- 02 全部达标。03、05 零接触完成，搬运 Loop p99 分别为 20.023 和 20.650 ms，按严格小于 20 ms 判定未通过。3 局从真实箱心升过 0.18 m 至骨盆 ≥0.68 m 且箱心 ≥0.56 m，20 Hz 采样的绝对横滚峰值分别为 4.128°、4.143°、3.817°，均未在该段翻倒。
- 01 有杂物接触，随后出现未持箱却放行的情况，最终触发俯仰保护。故障前最后 1 s 搬运 Loop 最大 8.952 ms。04 在接近箱子时横滚失稳，全程零杂物接触，未进入起身阶段。该局仅 365 个搬运步，最后 1 s 有 6 个慢步。全局最慢搬运步为 04 的 idx 539，Loop 61.392 ms，读状态 / 运动学与视觉 / 计算分别为 2.536 / 28.618 / 30.086 ms。仅凭这些同时出现的现象无法确定翻倒原因。两局故障后桥端均记录 RX 锁存，锁存后施加非零 kp 的步数均为 0。

### 17.3 抬箱放行与实测箱高

7/7 份 NPZ 的 `lift_stand_complete`、`lift_rise_steps`、`pelvis_z_m`、`est_obj_z_m`、`nav_detouring`、`nav_target_b` 类型和形状符合预期，二维目标为 `(N, 2)`。以下为首次放行的零基索引、放行步上的控制器估计、相邻两帧的仿真箱心高度、机体坐标下的导航目标，以及 `CARRY_ACTIVE` 内各阶段 `nav_detouring=1` 的步数。

| 会话 | idx | 起身步 | 估计骨盆 / 箱心 m | 真值箱心前 / 后 m | 目标 x / y m | 绕障步 接近 / 起身等待 / 放行后 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S4-01 | 2206 | 49 | 0.6812 / 0.7779 | 0.1692 / 0.1697 | +0.019 / -1.008 | 1410 / 0 / 71 |
| S4-02 | 1362 | 43 | 0.6805 / 0.6247 | 0.5937 / 0.6140 | +0.022 / +0.940 | 654 / 0 / 805 |
| S4-03 | 1461 | 44 | 0.6816 / 0.6246 | 0.6017 / 0.6199 | +0.011 / +0.940 | 523 / 0 / 773 |
| S4-04 | 未放行 | 0 | — | — | — | 343 / 0 / 0 |
| S4-05 | 1330 | 44 | 0.6807 / 0.6241 | 0.5979 / 0.6180 | -0.050 / +0.908 | 652 / 0 / 812 |
| S1-01 | 488 | 45 | 0.6835 / 0.6359 | 0.6108 / 0.6275 | +1.281 / -0.167 | 0 / 0 / 0 |
| S1-02 | 492 | 46 | 0.6816 / 0.6351 | 0.6281 / 0.6403 | +1.337 / -0.147 | 0 / 0 / 0 |

- **估计门槛通过。** 4 局 S4 和 2 局 S1 均在起身计数开始后首次同时满足 `pelvis_z_m ≥ 0.68` 与 `est_obj_z_m ≥ 0.56` 时放行，无 75 步超时放行。6 局等待期共 265 步，`nav_detouring` 全为 0。接近阶段的空手绕障单独计数。
- **S4-01 实际持箱核验失败。** idx 2186 估计箱高已达 0.5623 m，骨盆 0.5799 m，仍在等待。idx 2206 骨盆估计 0.6812 m、箱心估计 0.7779 m，`contact_intent=0.999`，当步开始绕障。只读姿态采样与该步相差 −3.62 / +48.23 ms，箱心仅 0.1692 / 0.1697 m。500 Hz 桥端记录全局最高也只有 0.2204 m。放行后连续 71 个搬运步估计箱高 ≥0.56 m，前后相邻真值均 <0.30 m。1.42 s 后触发 `pitch_exceeded(-36.2deg)`。
- 20 Hz 接触回放最后采到手指与箱子接触约在仿真 45.002 s，放行附近为 45.752～45.802 s。没有逐帧记录融合状态或双手真实夹持力，不能据此锁定估计误差来源。下一轮应优先复现这条轨迹，核对双手与箱体相对运动、融合状态、最近有效视觉时间及失去支撑后的估计更新。

### 17.4 R8-2 S1 直行与降晃复核

| 会话 | 总步数 | 全程 FSM / Loop p99 ms | 搬运 FSM / Loop p99 ms | ≥20 ms / 搬运步 | 踝抖动 ° | Age p99 / max ms | 状态或故障 · s | 落点 cm / C2 ° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1-01 | 1045 | 8.728 / 14.542 | 9.913 / 17.035 | 4/703 | 0.1225 | 0.000 / 0.000 | `SAFE_STAND` · 18.37 | 3.07 / 3.16 |
| S1-02 | 1046 | 12.471 / 20.776 | 14.611 / 22.374 | 13/701 | 0.1219 | 0.000 / 0.000 | `SAFE_STAND` · 18.47 | 2.23 / 4.38 |

两局使用 `--preset straight` 和 `--move_xy 0.90 0.0`，均完成，2,091 个记录步 Age 全为 0。搬运 Loop p99 相对第 15.3 节的 20.930 ms 一降一升，相对第 15.7 节的 18.776 ms 也一降一升。**0/2 低于 16 ms**，≥20 ms 共 17/1,404 步。第二局最慢步 idx 682 用时 44.927 ms，读状态 / 运动学与视觉 / 计算分别为 14.472 / 3.304 / 27.029 ms。两局踝部抖动均低于分析器 0.50° 参考线。

| 场景 | 基线 | 局数 | 全程踝抖动 ° | 相对变化 | 基线 Age p99 / max ms | 本次 Age p99 / max ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | `d011142` | 1→2 | 0.1155 → 0.1222 | +5.8% | 0.000 / 0.000 | 0.000 / 0.000 |
| S4 | `d011142` | 5→5 | 0.1648 → 0.1878 | +14.0% | 0.000 / 0.000 | 0.000 / 20.042 |

7 局 14,368 步中，LowState Age 非零 2 步，最大值 20.042 ms。TX WD / 写失败合计 0 / 0。仅 S4-02 的 idx 2505（`CARRY_ACTIVE`，19.976 ms）和 S4-05 的 idx 3131（手动结束后的 `DAMPING_HOLD`，20.042 ms）复用了上次状态。这两局的 Age p99 均为 0，单看 p99 会漏掉这两步。

沿用第 15.7 节算法，以下按**腿 / 腰 / 臂**排列，基线取该节本次复测的 `d011142`。S1 站定后 d2 和 qd RMS 均减小，S4 搬运段三组 d2 上升、qd RMS 下降。两版都完成的 S4-03、05 中，全程踝部抖动中位数为 0.1559° → 0.1715°。样本较少，不能把任一项变化单独归因于 100 Hz 发布。

| 场景 | 状态 | 局数 | 基线 d2 ° | 本次 d2 ° | 基线 qd RMS rad/s | 本次 qd RMS rad/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | `SAFE_STAND` | 1→2 | 0.0170 / 0.0103 / 0.0135 | 0.0126 / 0.0084 / 0.0086 | 0.1066 / 0.0839 / 0.1653 | 0.0761 / 0.0610 / 0.0978 |
| S1 | `SEARCH_AND_STAND` | 1→2 | 0.0272 / 0.0312 / 0.0268 | 0.0347 / 0.0316 / 0.0304 | 0.1423 / 0.1833 / 0.2326 | 0.1434 / 0.1804 / 0.2328 |
| S1 | `CARRY_ACTIVE` | 1→2 | 0.1076 / 0.0755 / 0.0689 | 0.1081 / 0.0781 / 0.0729 | 0.6466 / 0.3615 / 0.4869 | 0.6033 / 0.3479 / 0.4428 |
| S4 | `SAFE_STAND` | 2→3 | 0.0165 / 0.0141 / 0.0162 | 0.0151 / 0.0136 / 0.0169 | 0.0894 / 0.0891 / 0.1221 | 0.0857 / 0.0886 / 0.1052 |
| S4 | `SEARCH_AND_STAND` | 5→5 | 0.0217 / 0.0241 / 0.0214 | 0.0225 / 0.0254 / 0.0226 | 0.1079 / 0.1329 / 0.1760 | 0.1196 / 0.1511 / 0.1835 |
| S4 | `CARRY_ACTIVE` | 5→5 | 0.1376 / 0.0954 / 0.0732 | 0.1463 / 0.0965 / 0.0805 | 0.5879 / 0.4223 / 0.4386 | 0.5515 / 0.3244 / 0.3857 |

### 17.5 保留项

本版按第 16.4 节只跑离线门禁、S4 和 S1。S2 标定和 S5 双向抓包结果属于 `d011142`。实机 R1～R6、B1～B3 和 Jetson Orin NX `trtexec` FP16 编译均保持 **`PENDING_REAL`**。

---

## 18. Round 9 开发机审核、6-DoF 异步视觉防踢箱与空夹手护栏验收（2026-12-27）

> 对应审核对象：远程 Ubuntu 22.04 WSL2 在 `commit db18f56` 提交的 Section 17（Round 8 `51e1c65` 原生 DDS 实测）以及部署仿真直行停步“正脚踢箱”现场排查。

### 18.1 Round 8 远程里程碑与两类深层真凶定位

- **Round 8 (`51e1c65`) 已验证收敛项**：
  - **抬箱直立门禁（`0.68 m / 0.56 m`）全部命中**：`S4-02/03/05` 与 `S1-01/02` 均在真实直立（`est_obj_z = 0.624~0.636 m`, `pelvis_z = 0.681~0.684 m`, `rise_steps = 43~46`）后放行，起身段最大横滚仅 `3.82°~4.14°`（**0 次起身翻倒**），等待期 `265/265` 步 `nav_detouring == 0`；
  - **S4 零碰撞由 `2/5` 升至 `4/5`**（总接触子步 `3,432 -> 577`），完成率由 `2/5` 升至 `3/5`；
  - **S1 2/2 极高精度完成**（`3.07 cm / 3.16°` 与 `2.23 cm / 4.38°`），`2,091/2,091` 步 `LowState Age = 0.000 ms`，`SAFE_STAND` 腿/腰/臂高频抖动降至 `0.0126° / 0.0084° / 0.0086°`。
- **本轮彻底定位并根除的 3 个真凶**：
  1. **部署仿真直行停步正脚踢箱（无障碍 S1 也会发生）**：
     - 异步视觉链路（仿真桥 `40~80 ms` 渲染 + SHM + 视觉子进程 `40~100 ms` 聚类）总时延达 `100~250 ms`，机器人以 `0.5~0.65 m/s` 靠近箱子期间已向前跨出 `8~15 cm`；但旧版 `deploy_g1_onboard.py` 调用 `self.fusion.update()` 时未传入拍照时刻的 `T_W_torso_vision`，`pose_fusion_fsm.py` 仅补偿倾角旋转而未扣除前进平移，且 `gen_ema_alpha = 0.45` 做在躯干系内带来额外稳态拖尾；旧日志实锤 `r8_s1_clean` 走到 `ob_x = 0.405 m` 时被滞后视觉帧倒推回 `0.453 m`，导致多跨一步在蹲前将箱子踹飞 **`16.8 cm / 17.1°`**。
  2. **避障模式近距正对穿箱诱饵 & 深蹲手臂遮挡锚点漂移**：
     - `policy_runtime.py` `_plan_empty_avoid_b` 在机器人已走到 `d_box = 0.43 m` 正对箱子（`cos_head = 0.989`）时，若侧方杂物距连线仅差 1~2 cm（`< 0.22 m`），拒绝切换原生下蹲并把 `[bx, by]` 放大为 `1.15 m` 远的穿箱虚拟诱饵，迫使机器人踩过箱子；
     - 深蹲 `pelvis_z < 0.62 m` 时双臂穿过 35° 相机视野，多帧 `top_clipped` 边缘截断噪声以单帧 `< 9 cm` 连续覆写 `_world_hold_pos_w`，造成 Y 方向 `±8 cm` 游走导致抓偏脱手。
  3. **Section 17.3 `S4-01` 空手误判持箱（`est_obj_z = 0.778 m` vs 真值 `0.169 m`）**：
     - 真持箱实测双掌距恒在 `0.3005~0.3077 m`（1,888 帧）；旧版 `BLIND_FK_LOCK` 在箱子脱手滑落且 `contact_intent = 0.999` 时不检查掌距塌陷，导致双掌内夹至 `< 0.235 m` 仍锁死 FK 并关闭视觉。

### 18.2 Round 9 修复清单（已合入代码）

| 编号 | 对应问题 | Round 9 修复内容（已合入代码） |
| :--- | :--- | :--- |
| **F9-1** | 图像真实曝光时刻与 LIO 里程计错位（渲染 `40~80 ms` 之后才写时间戳） | 1. **`scripts/sim2real/virtual_g1_sim_bridge.py`**：在 `_AsyncSimCameraRenderer.submit_pose()` 拷贝物理位姿瞬间即记录 `cap_ts_ns = time.time_ns()`（渲染前），经 `_write_shm_frame_atomic(..., capture_ts_ns=cap_ts_ns)` 写入 SHM 帧头。<br>2. **`scripts/sim2real/gemini335_camera.py`**：实机 `OrbbecGemini335D2CReader` 在 `wait_for_frames` 返回瞬间记录 `cap_ts_s = time.time()`（D2C 对齐与 YUYV 转码前），与 SHM 统一时钟域。 |
| **F9-2** | 异步视觉缺少前进平移补偿 + 机体系 EMA 速度拖尾（引发直行踢箱 `14~17 cm`） + 深蹲遮挡锚点漂移 | 1. **`scripts/sim2real/deploy_g1_onboard.py`**：新增 50 Hz `PoseHistoryBuffer`（近 1.0 s 位姿环形缓冲，平移线性插值 + 旋转 SLERP），按帧曝光时间戳精确查出拍照瞬间的 `T_W_torso(t_cap)` 并传入 `self.fusion.update(..., T_W_torso_vision=T_vis)`；同时 `FastLioUdpReceiver.drain()` 融合 50 Hz 支撑脚 FK 高度使 `T_W_torso` 六自由度全 50 Hz 平滑。<br>2. **`scripts/sim2real/pose_fusion_fsm.py`**：`VISION_TRACK` 启用完整 6-DoF SE(3) 延迟补偿（`T_W_now^{-1} · T_W_cap · p_box_cap`）；静止箱子 `gen_obj_pos_b` 改为在**世界系做平滑再实时投影回当前躯干系**（消除前进稳态滞后）；深蹲 `pelvis_z < 0.62 m` 期间遇到 `top_clipped` 截断帧锁死干净的下蹲前世界锚点，站立期截断帧改为 `0.80/0.20` 温和融合且收紧跳变门限至 `6 cm`。 |
| **F9-3** | Section 17.3 `S4-01` 脱手空夹误判持箱 + 缺少 `fusion_state / palm_span_m` 审计列；避障近距正对误发 `1.15 m` 穿箱诱饵 | 1. **`scripts/sim2real/pose_fusion_fsm.py` & `policy_runtime.py`**：`BLIND_FK_LOCK` 抬手期（`palm_z > 0.34 m`）若双掌距塌陷 `< 0.235 m` 或张开 `> 0.44 m` 持续 10 步（`0.20 s`），强制退回 `RELEASE_HOLD` 唤醒视觉重新搜箱；`RELEASE_HOLD -> BLIND_FK_LOCK` 入口同样校核 `valid_clamp_span` 杜绝乒乓；若远离目标处脱手回落地面持续 10 步则自动复位 `has_lifted_box` 重抓。<br>2. **`scripts/sim2real/deploy_g1_onboard.py`**：`run.npz` 新增 `fusion_state` 与 `palm_span_m (float32)` 审计列（直接响应 Section 17.3 建议）。<br>3. **`scripts/sim2real/policy_runtime.py`**：`_plan_empty_avoid_b` 在 `d_box <= 0.56 m` 且已正对箱子（`heading_ready`）且正前方无实体遮挡（`min_chord_gap_2d >= 0.12 m`）时立即锁回原生下蹲，杜绝再发 `1.15 m` 穿箱诱饵。<br>4. **`tests/test_sim2real_deployment.py` (`TC-12` 第 14、15 项)**：新增 200 ms 行走视觉 6-DoF 平移补偿 + 世界系零拖尾 EMA 单测，以及 `S4-01` 空夹掌距塌陷退出 + 零乒乓回归单测。 |

### 18.3 Round 9 本地验收数据（Windows 11, CPU ONNX, `--no_stl`, 单线程 OMP/MKL/OpenBLAS）

- **6/6 自动化测试套件全过**（Suite 1~3 严格零 PyTorch）：
  - `tests/test_sim2real_deployment.py`：**9/9 PASS**（`26.224 s`，含 `TC-12` 第 14、15 项；`TC-11` 双进程 `fsm_p99 = 7.17 ms`、`loop_p99 = 11.01 ms`、`wd = 0`）
  - `scripts/sim2real/orin_check.py --mode all --ddim_steps 4`：**PASS**（`Py3.8 AST: checked=14 ok=True`，3/3 `opset=16, trt85_safe=True`，`tracker p50/p99 = 1.462 / 2.686 ms`，`generator p50/p99/max = 17.49 / 21.99 / 22.20 ms`，`astar p50 = 0.930 ms`，`loop_compute p50/p99 = 3.420 / 5.182 ms`）
  - `scripts/sim2real/build_g1_runner_bundle.py`：**PASS**（`23 files | 53.45 MiB | SHA256=07b0fa9a...`）
  - `test_gemini335_onboard_perception.py`、`test_v35_omni_upgrade.py`、`test_mujoco_sim2sim.py`：**3/3 PASS**
- **本地双进程 S1 防踢箱对照实测（`straight`, UDP+LIO+SHM, `noise_scale=1.0`, `action_delay_ms=12.0`）**：
  - **修复前**（`r7_sway_after` / `r8_s1_clean`）：停步冲至 `ob_x = 0.242 m`，下蹲前箱子被踹飞 **`14.2 cm (15.4°)` / `16.8 cm (17.1°)`**；
  - **修复后 `seed=43`**：全程走到下蹲最低点（`pelvis_z = 0.464 m`）箱子 **`0.0 cm / 0.0°` 纹丝不动**（精准刹停 `ob_x = 0.420 m`），最终 `SAFE_STAND` 落点 **`2.00 cm / 0.30°`**，`FSM / Loop p99 = 7.67 / 12.02 ms`，`TX WD = 0/0`；
  - **修复后 `seed=42`**：精准刹停 `ob_x = 0.417 m`（蹲前仅轻微触碰 `1.5 cm / 2.2°`），全程 `FSM / Loop p99 = 4.88 / 7.10 ms`（**0 步 ≥ 20 ms，`max = 18.18 ms`**），最终 `SAFE_STAND` 落点 **`5.88 cm / 3.23°`**，`TX WD = 0/0`。
- **本地双进程 S4 三随机种子连过（`rot90_clutter`, `seed=42 / 43 / 45`, UDP+LIO+SHM, `noise_scale=1.0`, `action_delay_ms=12.0`, `--enable_avoidance --move_xy 1.0 -0.6`）**：

| 本地 S4 种子 | 蹲前箱位移 | `obs=4` / 杂物接触 | `FSM / Full Loop / Carry Loop p99 ms` | 抬箱放行 `pz / est_oz` (步) | 持箱掌距 `fk_span` m | 终态与落点 `XY cm / C2 °` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `seed=42` | **`0.0 cm / 0.0°`** | `4` / **`0`** | `7.94 / 11.49 / 12.24`（≥20ms: 3步） | `0.682 / 0.628 m` (45) | `0.3001 ~ 0.3139` | **`SAFE_STAND`** · **`11.6 / 5.5`** |
| `seed=43` | `1.4 cm / 7.0°` | `4` / **`0`** | `7.86 / 12.87 / 13.34`（≥20ms: 10步） | `0.681 / 0.630 m` (47) | `0.2998 ~ 0.3191` | **`SAFE_STAND`** · `15.3 / 7.0` |
| `seed=45` | **`0.0 cm / 0.0°`** | `4` / **`0`** | `7.47 / 11.47 / 11.74`（≥20ms: **1步**） | `0.680 / 0.631 m` (45) | `0.3002 ~ 0.3178` | **`SAFE_STAND`** · `22.4 / 7.6` |

### 18.4 Round 9 远程主机收口复测清单（请追加至 Section 19，勿改动 Section 1~18）

| 编号 | 复测项 | 核心验收指标 | 状态 |
| :--- | :--- | :--- | :--- |
| **R9-0** | 零 PyTorch 离线门禁 (`TC-01~TC-12` + `orin_check.py --mode all --ddim_steps 4`) | `9/9 PASS`（含 `TC-12` 第 14 项 6-DoF 平移补偿 + 第 15 项空夹手掌距退出防乒乓）+ 原版 `orin_check` 通过 | 必测 |
| **R9-1** | **S1 `straight` 原生 DDS（2~3 局）** | 重点核对**下蹲前（`box_z <= 0.16 m`）箱子是否几乎无位移（不踢箱）**、`SAFE_STAND` 落点精度、`LowState Age == 0` 及搬运段 `Loop p99` | 必测（F9-1/2 防踢箱验收） |
| **R9-2** | **S4 `rot90_clutter` 原生 DDS（5 局，固定种子 `42/42/42/45/45`）** | 核对 `obs == 4`、零杂物接触、下蹲前不踢箱、`SAFE_STAND` 完成率提升；并核对 `run.npz` 新增 `fusion_state` 与 `palm_span_m` 列（确认真持箱 `~0.30 m`、无 `S4-01` 类空手误判持箱） | 必测（F9-1/2/3 综合验收） |
| **实机/Orin** | `R1~R6`、`B1~B3`、Jetson Orin NX `trtexec` FP16 引擎编译 | 保持 **`PENDING_REAL`** | `PENDING_REAL` |

---

## 19. Round 9 原生 DDS 复测

> 2026-12-27 20:51:43～20:59:48（北京时间），[`62a4237`](https://github.com/yzm671/sugar-fusion/commit/62a42376c2063a4db59a1d2a805ff1fb6895349a)，按第 18.4 节串行运行。**S1 三局完成，蹲前位移减小但仍有脚底触箱。S4 四局完成，一局在空手绕障时失稳。8 局未复现第 17.3 节的空手误放行。**

| 项目 | 结果 | 主要证据 |
| :--- | :--- | :--- |
| R9-0 离线 | 测试 **9/9 PASS**，原版 `orin_check` **2/3 PASS** | TC-12 第 14、15 项通过。独立性能检查首测两项超限，同参数两次复跑通过。 |
| R9-1 S1 | `SAFE_STAND` **3/3**，防踢箱仍有残留 | 蹲前最大位移 2.05～3.67 cm。落点 6.65～7.08 cm，搬运 p99 全部 < 20 ms，搬运段 Age 全为 0。 |
| R9-2 S4 | `SAFE_STAND` **4/5**，较第 17 节 3/5 多 1 局 | 4 局蹲前零位移、零杂物接触且搬运 p99 < 20 ms。02 识别出 4 个障碍，仍发生接触及横滚保护。 |
| 实机与 Orin | **`PENDING_REAL`** | R1～R6、B1～B3 和 Jetson Orin NX `trtexec` FP16 编译未执行。 |

**环境与统计口径**

- i5-10210U，4 核 8 线程，WSL2 Ubuntu 22.04.5，Python 3.10.12。`torch / torchvision / torchaudio` 均不可导入。真实 `unitree_sdk2py 1.0.1 + cyclonedds 0.10.2`、MuJoCo 3.5.0、ONNX Runtime 1.22.0 CPU。两段运行共 87 次电源采样均为插电最佳性能，每段结束均还原电源设置。
- `OMP_NUM_THREADS / MKL_NUM_THREADS / OPENBLAS_NUM_THREADS / LP_NUM_THREADS` 均设 1，OpenGL 实测 `llvmpipe`。核对了 8 局主控、仿真桥和子进程环境。原版 TC-09 内部只给解压包 `preflight` 和 `--help` 子进程重设 OMP / MKL 为 2，保留外层 `OMP_THREAD_LIMIT=1` 和 MKL 域上限 1。独立性能检查和 DDS 测试使用单线程设置。
- 无窗口，独立检出，仅启用 `lo`，使用内置 `box_spec.json`，无手工资产或外部 DDS 适配。桥端 `--transport dds --no_stl --noise_scale 1.0 --action_delay_ms 12.0`，主控 `--lowlevel_transport dds --camera_source shm --ddim_steps 4`，双方 `--dds_domain_id 1 --dds_interface lo`。8 局均同步首帧，TX WD / 写失败合计 0 / 0。
- 逐局执行 `analyze_run_npz.py <run.npz> --sim_truth <summary_json>` 及 `--json`，复算 16 份输出逐字节相同。全程采用分析器结果，搬运段按 `fsm_state == "CARRY_ACTIVE"` 重算 `loop_total_ms`。以首个记录步为时间原点，须同时有 `Placement latched` 和 `SAFE_STAND` 才算完成。成功后继续观察约 2.5 s，停桥并按 `o` 结束。

### 19.1 R9-0 零 PyTorch 离线门禁

`python tests/test_sim2real_deployment.py` 9/9 通过，22.363 s，无跳过。TC-08 闭环 723 步，误差 7.9 cm。TC-11 内部双进程 UDP 测试 325 步，FSM / Loop p99 为 12.88 / 18.93 ms，TX WD=0。TC-12 第 14 项验证 200 ms 视觉延迟下平移补偿及世界系平滑，Tracker 和 Generator 均恢复到 0.48 m（容差 0.002 m）。第 15 项模拟掌距塌至 0.18 m，13 步后为 `RELEASE_HOLD`，估计箱高 < 0.18 m，未立即重新锁定。

原版 `python scripts/sim2real/orin_check.py --mode all --ddim_steps 4` 独立执行。首测退出码 1，随后固定同参数复跑两次，退出码均为 0。三次 Py3.8 AST 均为 14/14，3 个 ONNX 均为 opset 16、`trt85_safe=True`。时间单位为 ms。

| 顺序 | Tracker p50 / p99 | Generator p50 / p99 / max | A* p50 | Loop Compute p50 / p99 | 结果 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 初测 | 2.158 / 11.209 | 36.07 / 45.10 / 45.11 | 2.473 | 8.096 / 16.180 | **FAIL** |
| 复跑 1 | 1.397 / 2.778 | 17.66 / 19.07 / 19.13 | 1.226 | 4.006 / 6.535 | PASS |
| 复跑 2 | 1.410 / 3.264 | 18.64 / 19.64 / 19.66 | 1.519 | 4.019 / 6.362 | PASS |

首测 Tracker p99 和 Loop Compute p99 分别超过 6、14 ms 预算，故未判为稳定通过。现有记录不能确定首测超限原因。

### 19.2 R9-1 S1 直行、蹲前位移与落点

`--preset straight`，主控 `--move_xy 0.90 0.0`。使用种子 42、43、42，覆盖第 18.3 节两种条件并重复默认种子。

| 会话 | 种子 | 总步数 | 全程 FSM / Loop p99 ms | 搬运 Loop p99 / max ms | ≥20 ms / 搬运步 | 全程 Age 最大 ms | 状态或故障 · s | 落点 cm / C2 ° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1-01 | 42 | 1010 | 10.025 / 14.967 | 16.343 / 24.587 | 2/664 | 0.000 | `SAFE_STAND` · 17.67 | 6.99 / 4.74 |
| S1-02 | 43 | 1008 | 7.951 / 12.745 | 11.296 / 17.670 | 0/665 | 19.594 | `SAFE_STAND` · 17.62 | 7.08 / 5.12 |
| S1-03 | 42 | 1015 | 10.303 / 15.445 | 14.794 / 32.113 | 5/666 | 0.000 | `SAFE_STAND` · 17.80 | 6.65 / 3.54 |

**位移口径。** 只读仿真桥的相机位姿缓冲，以曝光时间对齐控制日志。8 局共 7,211 个 20 Hz 仿真姿态样本，首末序号间无缺帧。表中数值为相对箱子初始姿态的最大 XY 位移和最大绝对偏航变化，两项独立取峰值。蹲前以骨盆首次低于 0.62 m 为界，蹲底为第一次举箱前骨盆最低点。触地窗口从初始位置到箱心首次 > 0.16 m 的前一帧，只取起始连续 `box_z ≤ 0.16 m` 段，排除放箱阶段。接触用同版 MuJoCo 场景逐帧回放，20 Hz 可能漏掉短时接触。

| 会话 | 蹲前 cm / ° | 至蹲底 cm / ° | 首次升过 0.16 m 前 cm / ° | 脚底触箱采样 |
| :--- | ---: | ---: | ---: | ---: |
| S1-01 | 2.58 / 3.52 | 2.58 / 3.52 | 2.97 / 7.67 | 未采到 |
| S1-02 | 3.67 / 4.93 | 3.67 / 4.93 | 4.00 / 6.58 | 右脚 · 7.902 s |
| S1-03 | 2.05 / 2.99 | 2.05 / 2.99 | 2.60 / 5.93 | 未采到 |

- 02 在仿真 7.902 s 采到右脚底与箱子接触，7.952 s 已偏移 2.75 cm，9.252 s 骨盆才降到 0.62 m 以下。01、03 也在下蹲前发生位移，未直接采到脚底接触。**无法确认已消除踢箱。**
- 按相同口径复算第 17 节同机种子 42 的两局 S1，蹲前最大位移为 9.85、6.48 cm。本轮同种子为 2.58、2.05 cm，两局中位数 8.17 → 2.32 cm（-71.6%）。本轮同种子落点误差 6.99、6.65 cm，高于第 17 节的 3.07、2.23 cm。样本有限。
- 1,995 个搬运步 Age 均为 0，7 步 ≥20 ms。全程严格零 Age 为 2/3，唯一非零值来自 02 手动结束后的最后一帧 `DAMPING_HOLD`（idx 1007，19.594 ms）。Age 表示主控是否复用旧状态。

### 19.3 R9-2 S4 避障搬运

桥端 `--preset rot90 --clutter`，主控 `--enable_avoidance --move_xy 1.0 -0.6`。固定顺序 42 / 42 / 42 / 45 / 45。

| 会话 | 种子 | obs=4 / 搬运步 | 接触子步 | 全程 FSM / Loop p99 ms | 搬运 Loop p99 / max ms | ≥20 ms / 搬运步 | 全程 Age 最大 ms | 状态或故障 · s | 落点 cm / C2 ° |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S4-01 | 42 | 2796/2796 | 0 | 11.180 / 17.942 | 17.814 / 39.145 | 11/2796 | 0.000 | `SAFE_STAND` · 61.61 | 11.41 / 6.14 |
| S4-02 | 42 | 1521/1521 | 4,885 | 12.594 / 19.575 | 20.712 / 32.088 | 19/1521 | 0.000 | 横滚 -89.1° · 37.33 | 未完成 |
| S4-03 | 42 | 2823/2823 | 0 | 10.964 / 17.563 | 17.981 / 48.422 | 22/2823 | 0.000 | `SAFE_STAND` · 61.90 | 18.24 / 0.22 |
| S4-04 | 45 | 2899/2899 | 0 | 12.019 / 19.510 | 19.868 / 49.395 | 27/2899 | 0.000 | `SAFE_STAND` · 63.70 | 11.63 / 1.83 |
| S4-05 | 45 | 2955/2955 | 0 | 9.745 / 16.648 | 17.052 / 43.543 | 12/2955 | 19.754 | `SAFE_STAND` · 64.49 | 3.90 / 3.54 |

| 会话 | 蹲前 cm / ° | 至蹲底 cm / ° | 首次升过 0.16 m 前 cm / ° | 脚底触箱采样 |
| :--- | ---: | ---: | ---: | ---: |
| S4-01 | 0.00 / 0.00 | 0.00 / 0.00 | 0.56 / 1.95 | 未采到 |
| S4-02 | 7.07 / 12.97 | 未完成下蹲 | 未举起 | 左脚 · 27.702 s |
| S4-03 | 0.00 / 0.00 | 0.31 / 0.43 | 0.31 / 1.61 | 未采到 |
| S4-04 | 0.00 / 0.00 | 0.00 / 0.00 | 0.61 / 1.01 | 未采到 |
| S4-05 | 0.00 / 0.00 | 0.00 / 0.00 | 0.80 / 1.69 | 未采到 |

- `obs == 4` 覆盖 12,994/12,994 个搬运步。01、03、04、05 均未在下蹲前移动箱子，举箱前最大偏移 ≤0.81 cm，均无杂物接触、无起身翻倒并完成。以第 17 节同一组条件计，全部达标由 1/5 升至 4/5，`SAFE_STAND` 由 3/5 升至 4/5，零接触仍为 4/5。完成局的落点误差在 3.90～18.24 cm 之间。
- 搬运 Loop p99 的单局中位数 20.023 → 17.981 ms。≥20 ms 共 91/12,994 步（0.70%，上轮 1.18%）。只有 02 的搬运 p99 超限。12,994 个搬运步 Age 均为 0，05 的最后一帧 `DAMPING_HOLD` 为 19.754 ms（idx 3347）。
- **02 在空手绕障时失稳。** 桥端 4,885 个杂物接触物理子步全部来自该局（上轮合计 577）。回放在仿真 26.352 s 采到右脚底接触桌腿，27.702 s 左脚底接触箱子，27.852 s 箱子已偏移 5.67 cm、转动 10.89°。与触箱最接近的控制步 idx 1313（相差约 7 ms）记录 `VISION_TRACK`、`nav_detouring=1`、`obj_pos_b[:2]=(0.225, 0.373) m`，箱子在侧前方。建议优先复查这一段的侧向足部净空。
- 02 未正常下蹲和举箱，表中“蹲前”只表示失稳时骨盆首次低于 0.62 m 前的窗口。箱心最高 0.151 m，计至故障前最后一个搬运姿态，触地窗口最大偏移 11.59 cm / 26.24°。保护前最后 1 s 有 7 步 ≥20 ms，无法仅凭时间关联认定翻倒由超时引起。保护后桥端 `rx_watchdog_latched=true`，`rx_post_latch_applied_nonzero_kp_steps=0`。

### 19.4 R9-2 持箱判定与双掌距

8/8 份 `run.npz` 均包含逐步 `fusion_state`、`palm_span_m`（float32）。使用 29 关节实测角、同版 MuJoCo 模型与掌心偏置独立重算全部 14,989 个搬运步，掌距与日志最大绝对差 < 3 × 10⁻⁸ m。

“FK 锁定”指 `BLIND_FK_LOCK`。“高位真持箱”取相邻两帧仿真箱心均 ≥0.56 m 且已锁定的控制步。用两侧真值核对 `lift_stand_complete` 首次置位，idx 从 0 起算。另扫描全部搬运步，检查估计箱高 ≥0.56 m 而相邻两帧真值均 <0.30 m 的情况。

| 会话 | FK 锁定步 | 锁定掌距 m | 高位真持箱步 | 高位掌距 m | 放行 idx / 起身步 | 估计骨盆 / 箱心 m | 放行前 / 后真值箱心 m |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1-01 | 423 | 0.3020～0.3147 | 265 | 0.3020～0.3062 | 489 / 47 | 0.6829 / 0.6400 | 0.6157 / 0.6302 |
| S1-02 | 428 | 0.3014～0.3132 | 265 | 0.3014～0.3055 | 486 / 48 | 0.6861 / 0.6410 | 0.6185 / 0.6316 |
| S1-03 | 428 | 0.3015～0.3142 | 265 | 0.3015～0.3056 | 492 / 48 | 0.6825 / 0.6374 | 0.6250 / 0.6384 |
| S4-01 | 1718 | 0.3000～0.3144 | 1545 | 0.3000～0.3052 | 1390 / 46 | 0.6813 / 0.6318 | 0.6163 / 0.6318 |
| S4-02 | 0 | — | 0 | — | 未放行 | — | — |
| S4-03 | 1687 | 0.2998～0.3142 | 1515 | 0.2998～0.3045 | 1425 / 43 | 0.6841 / 0.6275 | 0.6125 / 0.6285 |
| S4-04 | 1701 | 0.3001～0.3130 | 1524 | 0.3001～0.3053 | 1509 / 46 | 0.6839 / 0.6374 | 0.6137 / 0.6280 |
| S4-05 | 1792 | 0.2999～0.3142 | 1612 | 0.2999～0.3048 | 1438 / 44 | 0.6801 / 0.6206 | 0.6050 / 0.6225 |

- 每个成功局均按 `VISION_TRACK → BLIND_FK_LOCK → RELEASE_HOLD → VISION_TRACK` 转换，只进入锁定一次。7 次放行时估计骨盆和箱心均达 0.68 / 0.56 m，前后仿真箱心也均 ≥0.56 m。S4-02 全部 1,521 个搬运步都在 `VISION_TRACK`，无 FK 锁定或起身放行。
- S4 共 6,898 个锁定步，其中 6,196 步为高位真持箱，掌距 0.2998～0.3053 m。全部 8 局共 8,177 个锁定步，掌距 <0.235 m 或 >0.44 m 的步数为 0。全部搬运步中，估计高、真值低的异常为 **0/14,989**。
- **本轮未复现空手误判持箱。** 原生 DDS 仿真没有自然触发连续 10 步异常掌距退出条件。异常退出和防止立即重新锁定由 TC-12 第 15 项覆盖，在线触发后的恢复行为仍需另行验证。

---

## 20. Round 10 原生 CycloneDDS 双进程手动启停验收

> 2026-12-27 22:26～22:39（北京时间），测试提交 [`a6b7513`](https://github.com/yzm671/sugar-fusion/commit/a6b751332b8cf3fa896eb0842b25f2219283560a)。按[部署指南](REAL_ROBOT_SIM2REAL_DEPLOY_GUIDE.md)第 1、3.5 节执行。**手动启停及搬运 3/3 完成，持箱暂停后成功续搬。** 仍需关注蹲前触箱、暂停时的前移和独立包首测性能超限。

| 项目 | 结果 | 证据 |
| :--- | :--- | :--- |
| R10-0 离线回归 | **9/9 PASS**，源码 `orin_check` **3/3 PASS** | TC-12 第 16～20 项全部通过。打包与校验通过，额外的解压包 `check` 为 **2/3 PASS**。 |
| R10-1 搬距上限 | **PASS** | 9.00 m 请求在建立连接前被拒绝，退出码 1，网络系统调用 0 次。 |
| R10-2 手动启停 | **3/3** | 早按 Enter 被拦截，等 `g` 期间无偷跑，放箱后自动锁站，按 `o` 后首个控制帧即进入阻尼。全部 3,747 步 Age 为 0，TX 看门狗 / 写失败合计 0 / 0。 |
| 持箱暂停 | 抓握保持，**电机目标角仍变化** | 100 个暂停步都保持持箱，40 个仿真姿态均有双手接触。从暂停段首帧到末帧，箱心仍前移 15.05 cm。 |
| 实机与 Orin NX | **`PENDING_REAL`** | R1～R6、B1～B3、Jetson Orin NX `trtexec` FP16 均未执行。 |

**环境和运行方式**

- i5-10210U（4 核 8 线程），WSL2 Ubuntu 22.04.5，Python 3.10.12，MuJoCo 3.5.0，ONNX Runtime 1.22.0 CPU，真实 `unitree_sdk2py 1.0.1`、`cyclonedds 0.10.2`。独立检出原提交，`torch / torchvision / torchaudio / sugar_rl / sugar_il` 均不可导入。使用内置 `box_spec.json`，未改源码，未加 DDS 适配。
- 46 次电源采样均为插电最佳性能，测试后恢复原模式。`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1`，渲染器实测为 llvmpipe。逐局核对主控、仿真桥和子进程环境。原版 TC-09 只在临时解压包的两个子进程（`preflight` 和 `--help`）内重设 OMP / MKL 为 2，外层保留 `OMP_THREAD_LIMIT=1` 和 `MKL_DOMAIN_NUM_THREADS=MKL_ALL=1`。另在四个变量均为 1 时独立复查了解压包。
- 每局单独使用只含 `lo` 的网络命名空间。桥和主控均为原版 CLI，双方使用 `--dds_domain_id 1 --dds_interface lo`，共用 `/dev/shm/fusion-gemini335-r10.v1`。桥端 `--preset straight --seed 42 --transport dds --no_stl --noise_scale 1.0 --action_delay_ms 12.0 --max_sec 75 --summary_json /tmp/r10_truth.json`。主控 `--lowlevel_transport dds --camera_source shm --move_xy 0.90 0.0 --manual_start --ddim_steps 4 --max_sim_sec 70`。PTY 发送按键，未传 `--auto_enter_after_sec` 或 `--no_exit_prompt`。每局分别保存真值，退出后清理临时 SHM。

### 20.1 R10-0 离线回归与独立包

`python tests/test_sim2real_deployment.py` 首次执行 9/9 通过，24.007 s，无跳过。TC-08 闭环 723 步，落点误差 7.9 cm。TC-11 内部 UDP 双进程 325 步，FSM / Loop p99 为 7.80 / 12.16 ms，Age 最大 0 ms，TX WD=0，主动控制期间最低骨盆 0.451 m。

| TC-12 | 通过的断言 |
| :--- | :--- |
| 16 整姿门禁 | 50 步提前接管及 20° 横滚接管均被拒，完成 125 步且直立后放行并记录围栏原点。 |
| 17 手动启动和围栏 | 提前 `g` 和 3.20 m 搬距被拒。合法目标连续观察 30 步仍锁站，按 `g` 才启动。距原点 3.80 m 超过 3.50 m 围栏时软停，按 `p` 返回未就绪的搜索状态。 |
| 18 三档温保 | 75 / 85 / 95 °C 阈值，用 78 / 87 / 96 °C 分别验证告警、软停和硬停，96 °C 写入 NPZ。 |
| 19 堵转 | 瞬态 10 步不触发，正常运动清零。连续 25 步堵转后硬停，定位 SDK 3。 |
| 20 Debug Mode | 模拟 MotionSwitcher 验证释放成功和超时拒绝。`lo` 走 `sim2sim_loopback_skip`，三局实际收到 `mode_machine=5`。真机运控释放待实测。 |

原版 `python scripts/sim2real/orin_check.py --mode all --ddim_steps 4` 首测通过，输出 `Py3.8 AST: checked=14 ok=True`。三个 ONNX 均为 opset 16、`trt85_safe=True`。原版 `scripts/sim2real/build_g1_runner_bundle.py` 生成 23 项、53.46 MiB 的包，归档 SHA256 为 `9de5f691604e05eb4362cea200a58a89d3bcc3c9e4256816f2298c3d1f3316b5`。

在源树外解压后，`SHA256SUMS` 22/22 通过，20 个打包输入与源码逐字节相同。`run_real.sh preflight` 的 AST 为 13/13，差异只有未分发的 `virtual_g1_sim_bridge.py`。通过 `bash -x` 配合 `--help` 核对 `session`、`session-clutter` 均默认携带 `--manual_start`，后者另带 `--enable_avoidance`。

额外执行 `bash run_real.sh check --ddim_steps 4` 时首测超出 Loop Compute 14 ms 预算，随后交替复跑两组。以下为实测顺序，单位 ms。

| 运行 | Tracker p50 / p99 | Generator p50 / p99 / max | A* p50 | Loop Compute p50 / p99 | 结果 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 源码首测 | 1.572 / 2.998 | 19.23 / 20.70 / 20.80 | 1.247 | 4.162 / 6.952 | PASS |
| 解压包首测 | 1.600 / 3.260 | 18.55 / 20.53 / 20.57 | 1.252 | 4.261 / 18.355 | **FAIL** |
| 源码复跑 1 | 1.670 / 2.874 | 19.75 / 21.18 / 21.22 | 1.656 | 4.683 / 6.868 | PASS |
| 解压包复跑 1 | 1.528 / 2.879 | 18.20 / 19.44 / 19.46 | 1.250 | 4.217 / 5.897 | PASS |
| 源码复跑 2 | 1.549 / 3.361 | 21.29 / 28.70 / 29.04 | 1.262 | 4.258 / 7.627 | PASS |
| 解压包复跑 2 | 1.555 / 2.996 | 18.81 / 20.68 / 20.69 | 1.267 | 4.151 / 6.633 | PASS |

解压包首次超限未在后两次复现，原因未定。以上为本机 CPU 检查，未测 Orin NX 推理性能。

### 20.2 R10-1 搬距越界拒绝

在隔离回环环境中执行 `python -u scripts/sim2real/deploy_g1_onboard.py --lowlevel_transport dds --dds_domain_id 1 --dds_interface lo --move_xy 9.0 0.0 --manual_start --no_exit_prompt`。原版 CLI 在第 2794 行抛出 `ValueError: Refusing --move_xy (9.0, 0.0): norm 9.00m exceeds max_move_dist_m=2.50m!`，退出码 1。未进入 `Connecting...`，`strace -f -e trace=network` 记录为空，确认在尝试连接前拦截。

### 20.3 R10-2 手动门禁与放箱锁站

从 `LowState synced` 计时。三局提前按 Enter 均打印 `[BLOCKED] PRE_HANGING ramp incomplete (40/125 steps, 1.7s left)`，继续保持 `PRE_HANGING`。第 125 个控制步均打印 `[READY] PRE_HANGING 2.5s ramp complete!`。首步从 t≈0 开始，因此提示实测约 2.48 s。第二次 Enter 均在 2.5 s 后，进入 `GROUND_VERIFY` 并自动通过地面校验。

| 会话 | 提前 Enter s | READY s | 再次 Enter s | ARMED 等待 s / 步 | g 至首个搬运帧 ms | 自动 SAFE_STAND 至 o s / 步 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1-01 | 0.8018 | 2.4852 | 2.6261 | 4.0003 / 200 | 13.980 | 2.5014 / 125 |
| S1-02 | 0.8011 | 2.4829 | 2.6234 | 4.0004 / 200 | 13.440 | 2.5020 / 126 |
| S1-03 | 0.8006 | 2.4858 | 2.6273 | 4.0017 / 200 | 6.278 | 2.5002 / 126 |

三局均打印 `[ARMED] Stand-locked & box ready`。等待的 600 步全部为 `SEARCH_AND_STAND`。以桥端渲染位姿在同版 MuJoCo 场景回放，等待的 240/240 个 20 Hz 样本均为双脚着地，脚底中心相对各局等待起点最大水平位移 0.92 mm，箱子未移动。按 `g` 后首个控制帧均转入 `CARRY_ACTIVE`。放箱后三局均打印 `Placement latched -> SAFE_STAND`，没有自动阻尼或再次起步。

`analyze_run_npz.py` 的状态序列如下，括号内是按 NPZ 连续段复算的步数。

- S1-01　`PRE_HANGING(132) → GROUND_VERIFY(2) → SEARCH_AND_STAND(282) → CARRY_ACTIVE(670) → SAFE_STAND(125) → DAMPING_HOLD(1)`
- S1-02　`PRE_HANGING(132) → GROUND_VERIFY(2) → SEARCH_AND_STAND(285) → CARRY_ACTIVE(666) → SAFE_STAND(126) → DAMPING_HOLD(1)`
- S1-03　`PRE_HANGING(132) → GROUND_VERIFY(2) → SEARCH_AND_STAND(290) → CARRY_ACTIVE(400) → PAUSED_STAND(100) → CARRY_ACTIVE(272) → SAFE_STAND(126) → DAMPING_HOLD(1)`

**S1-03 持箱暂停。** 箱心 x=1.255 m、高 0.702 m 时按 `p`。两次 `p` 相隔 2.00045 s，idx 824～923 暂停，924 恢复。进入与恢复日志均为 `holding_box=True`，暂停期间 `BLIND_FK_LOCK` 和 `contact_intent=1` 均为 100/100，掌距 0.30084～0.30414 m。40/40 个姿态样本中双手均与箱体接触，箱心高 0.6685～0.7107 m，未掉箱，续搬后正常放箱。

- 暂停段首末采样间，箱心沿 X 前移 15.05 cm，骨盆前移 13.18 cm。最后 0.5 s 箱心相对该窗口首帧的最大水平位移为 1.52 cm。
- `pause_to_stand` 和 `_compute_pause_cmd_bfs` 固定高层抓握参考，TC-05～07 已验证该层。Tracker 仍逐帧输出 PD 目标，暂停 100 步的 SDK 15～28 目标均能在 DDS 抓包中匹配，218 包臂部 `kp` 均为正。SDK 18 的 `q_cmd_sdk` 峰峰值 0.448 rad，实测角峰峰值 0.419 rad。**抓握保持通过，若要求逐关节目标角完全不变，则不满足。**

### 20.4 R10-2 阻尼切换和回环抓包

在 `SAFE_STAND` 后等待约 2.5 s 按 `o`。三局的第一个后续控制帧即为 `DAMPING_HOLD`，退出原因为 `operator_o_key`。原生提示挂稳后按 Enter，实际保留约 2 s 再按 Enter 保存，三局均恢复了 PTY 设置。下表时间从 PTY 写键起算，首帧取 NPZ 的 `t_s`，首包取 `lo` 入站时间。两个计时点都早于终端阻尼提示。

| 会话 | o 至阻尼帧 ms | o 至首个纯阻尼包 ms | 按键后、首帧前正 kp 包 | 阻尼包数 | 阻尼后异常包 | 均频 Hz | 间隔中位 / 最大 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1-01 | 3.281 | 7.504 | 1 | 205 | 0 | 100.59 | 10.161 / 12.128 |
| S1-02 | 14.085 | 16.950 | 2 | 204 | 0 | 99.68 | 10.298 / 11.400 |
| S1-03 | 13.942 | 17.885 | 3 | 205 | 0 | 100.66 | 10.198 / 11.044 |

被动采集回环入站 RTPS，按 Unitree IDL 解码，复核 CRC、原始字段和序号。共 8,864 个 LowCmd，三局均无序号缺口、重复或内核丢包。按键写入至下一控制帧开始前共 6 个正 `kp` 站立包。**从阻尼帧开始未再观察到正 `kp`，后续 614/614 包的 29 个关节均为 `kp=0, kd=8.0`，速度与力矩前馈均为 0。** 写键与状态切换之间仍有最多一个控制周期的等待。

频率按首末纯阻尼包间隔与序号差计算。S1-01 搬运期、S1-03 阻尼期分别观测到系统时钟回拨约 595.07、537.39 ms。按 RTPS 序号和同步记录的系统时钟与单调时钟之差分段校正抓包时间。两次回拨均未落在按 `o` 到首个阻尼包之间。

### 20.5 R10-2 黑匣子统计与仿真真值

逐局运行 `analyze_run_npz.py <run.npz> --sim_truth <r10_truth.json>` 和 `--json`，6 份输出复算一致。三局状态新鲜度 `LowState Age` 的 p99 和最大值均为 0 ms，`TX Watchdog Trips / Write Fails` 每局 0 / 0，桥端 `rx_watchdog_latched=false`。无障碍场景确认障碍数和杂物接触均为 0。仿真 `motor_temp_max_c` 全为 0 °C，仅验证列存在，三档温保依靠离线注入验证。

| 会话 | 步数 / 时长 s | FSM p99 ms | Loop p50 / p99 / max ms | 全程 ≥20 ms 步 | 搬运 p99 ms | 搬运 ≥20 ms / 步 | 规划请求 / 交付 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1-01 | 1212 / 24.23 | 8.215 | 5.947 / 13.187 / 30.167 | 2 | 10.276 | 0 / 670 | 28 / 28 |
| S1-02 | 1212 / 24.23 | 11.050 | 6.062 / 16.403 / 22.625 | 2 | 17.820 | 2 / 666 | 28 / 28 |
| S1-03 | 1323 / 26.45 | 10.000 | 6.245 / 15.272 / 25.474 | 3 | 16.261 | 3 / 672 | 29 / 29 |

| 会话 | 异步视觉 p50 / p99 ms | 关节速度峰值 rad/s | 跟踪误差峰值 rad | 踝高频抖动 ° | 最小估计目标距离 cm / 最大接触意图 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| S1-01 | 9.941 / 118.282 | 2.829 | 1.731 | 0.103 | 0.42 / 1.00 |
| S1-02 | 9.712 / 174.090 | 3.392 | 1.644 | 0.101 | 6.55 / 1.00 |
| S1-03 | 10.827 / 190.768 | 4.060 | 1.647 | 0.124 | 1.47 / 1.00 |

全程和 `CARRY_ACTIVE` 的 Loop p99 均 < 20 ms，FSM p99 均 < 14 ms。全程仍有 7/3,747 步 ≥20 ms，其中 S1-01 锁站 2 步，S1-02 和 S1-03 搬运分别 2 和 3 步。三局搬运合计 5/2,008 步。最慢一步为 S1-01 idx 1153，`read_ms / kin_vis_ms / compute_ms` 为 1.135 / 13.127 / 15.809 ms。

骨盆高度采用 TC-11 的 `min_pelvis_z_active_m > 0.38 m`。第 3.5 节未单独规定落点数值，本轮借用第 7.2 节的 XY < 15 cm、C2 < 15° 作对照。按 `o` 前取锁站期最后一个姿态，最终值取仿真桥 `summary_json`。三局两种口径均达标。

| 会话 | 蹲前最大位移 cm | 按 o 前 XY cm / C2 ° | 桥端最终 XY cm / C2 ° | 主动最低骨盆 m | 全程最低骨盆 m | 最高箱心 m |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1-01 | 5.44 | 1.66 / 7.13 | 1.66 / 7.13 | 0.4442 | 0.0968 | 0.7114 |
| S1-02 | 2.12 | 10.02 / 1.15 | 9.44 / 1.33 | 0.4434 | 0.0926 | 0.7174 |
| S1-03 | 3.06 | 2.18 / 9.75 | 2.18 / 9.75 | 0.4460 | 0.0912 | 0.7129 |

- **接近箱子时仍有脚底接触。** 沿用第 19 节骨盆首次低于 0.62 m 前的水平位移口径。三局在仿真 11.352 / 11.502 / 11.602 s 分别采到右脚底接触箱子。按指南第 7.1 节 ≤4 cm 的附加参考线为 2/3，S1-01 超出 1.44 cm。姿态缓冲只读采样共 1,625 帧，序号连续。20 Hz 回放可能漏掉短时接触。
- **区分锁站和按键后的阻尼阶段。** 三局在锁站观察期间箱子均未移动。虚拟吊架在落地后已释放，按 `o` 后纯阻尼导致机体下沉，全程骨盆最低值出现在此阶段。S1-02 在 26.402～26.552 s 采到右腿接触已放置的箱子，箱心相对按键前水平移动约 9.2 mm，因此评估放箱精度优先看按键前的 10.02 cm。

## 21. Round 11 · v3.5c 权重、交付包与原生 CycloneDDS 验收

**2026-12-28，测试基线 `v2-speed-opt@505f330`。结论为暂缓实机分发。** 权重与包完整性通过，S1 在 30 ms 延迟下完成搬运。S1 手动首局按 `g` 被拒，同配置补测一次完成。S4 识别 4 个障碍物且无杂物接触，但箱子侧翻，锁站时落点已超差。首轮三项仅 R11-2 完整通过，未向 PC2 分发或启动硬件。物理实机 `R1～R6`、`B1～B3` 及 Orin NX `trtexec` FP16 均为 **`PENDING_REAL`**。

### 21.1 测试基线与交付包

- Windows 工作树与独立 Linux 检出均为 `505f3309c7d9f4bdc12638dbd2728fe1f036b6d7`，`git rev-parse --short HEAD` 均输出 `505f330`。沿用 `v35b_onnx` 路径和 `v35b` 包名。源码权重、包内 `SHA256SUMS` 条目和解压后的 `sim2real/models/v35b_onnx/tracker.onnx` 三处 SHA-256 均为 `9683697b77140235e5374cae15fe08699797a6ce9d77e863ba612fb3e616f231`，匹配指定的 v3.5c。
- WSL2 x86_64，i5-10210U（4 核 8 线程），Python 3.10.12，MuJoCo 3.5.0，ONNX Runtime 1.22.0，`unitree_sdk2py 1.0.1` 与 `cyclonedds 0.10.2`。禁用用户包，`torch / torchvision / torchaudio` 均不可发现。全程设置 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1`，软件渲染使用 llvmpipe。正式测试和打包期间，主机约每 5 s 采样一次，318/318 次均为插电且最佳性能生效。
- 原版 `scripts/sim2real/build_g1_runner_bundle.py` 生成 `sim2real/dist/fusion-g1-runner-v35b.tar.gz`，56,053,364 字节，归档 SHA-256 为 `b3561885eb24b0aae22449713c4fa134b4fed2a83faa7d0f9d7ba3baf8e095c6`。源树外解压共 23 个文件，清单校验 22/22，`REVISION.txt` 指向 `505f3309c7d9`。独立 `preflight` 通过。源码 Py3.8 AST 为 `checked=14 ok=True`，包内不含仿真桥，故为 `checked=13 ok=True`。用 `bash -x` 核对 `run_real.sh session --help` 和 `session-clutter --help` 的实际命令，两者默认均带 `--manual_start`，后者另带 `--enable_avoidance`。归档只保留在本地。

### 21.2 离线回归与性能波动

原版 `python -u tests/test_sim2real_deployment.py </dev/null` **9/9 PASS**，含 TC-12。TC-08 零 PyTorch ONNX 闭环 671 步，`latched=True`，最低骨盆 0.434 m，最高箱心 0.687 m，落点 **8.7 cm**。TC-11 自带 UDP/SHM 回归 325 步进入 `CARRY_ACTIVE`，Loop p99 16.41 ms，LowState Age 最大 0 ms，WD 0。下节另测原生 DDS。

保留首轮异常记录。首次运行 8/9，TC-11 第 4 步从 `PRE_HANGING` 直接进入 `DAMPING_HOLD`。同一启动方式的标准输入探针读到外层 shell 尾行 `# eol`，第 4 个字符为阻尼键 `o`，与逐步读键及退出时序吻合。首轮临时日志未留存退出原因，无法断言因果。隔离继承的标准输入后重跑完整套件，未修改测试或源码。

原版 `python -u scripts/sim2real/orin_check.py --mode all --ddim_steps 4` 和独立包 `bash run_real.sh check --ddim_steps 4` 的主机实测如下，单位均为 ms。

| 执行位置 | Tracker p50 / p99 | Generator p50 / p99 / max | Loop compute p50 / p99 | 判定 |
| :--- | ---: | ---: | ---: | :--- |
| 源树 1 | 1.442 / 2.612 | 17.53 / 18.45 / 18.46 | 4.035 / 6.403 | PASS |
| 源树 2 | 2.511 / 6.407 | 26.56 / 30.97 / 31.06 | 5.700 / 10.052 | FAIL，Tracker p99 超过 6.0 |
| 源树 3 | 1.363 / 2.649 | 16.17 / 18.39 / 18.47 | 3.804 / 6.137 | PASS |
| 独立包 | 1.459 / 3.275 | 18.67 / 24.69 / 25.01 | 4.036 / 6.793 | PASS |

源码独立检查 2/3 通过，Tracker 尾延迟存在波动。三份 ONNX 均为 opset 16，静态检查未见禁用算子。此处未在 Orin NX 上运行 TensorRT。

### 21.3 原生 DDS 场景与手动启停

仿真桥与主控在仅有 `lo` 的独立网络命名空间运行，使用仓库原生 `--transport dds` / `--lowlevel_transport dds`，两端 `--dds_domain_id 1 --dds_interface lo`。仿真桥共用 `--seed 42 --no_stl --noise_scale 1.0`，下表延迟为 `--action_delay_ms`，主控共用 `--camera_source shm --ddim_steps 4`。无外部 DDS 适配器，无手工生成的资产。按 R11-1、R11-2、R11-3 顺序运行，最后仅为完成手动流程补测 R11-1B。未重测 S2/S5。

| 会话 | 场景与主控参数 | 实测结论 |
| :--- | :--- | :--- |
| R11-1 | `straight`，12 ms，`--move_xy 0.90 0.0 --manual_start` | 首按 `g` 被拦，未搬运，手动流程未通过 |
| R11-1B | 同上，独立补测 | 首按 `g` 启动，放箱后自动锁站，按 `o` 进入阻尼，完整流程通过 |
| R11-2 | `straight`，30 ms，`--move_xy 0.90 0.0`，主控 30 s | 无翻倒，进入 `SAFE_STAND` 并保持约 14.00 s，单局通过 |
| R11-3 | `rot90 --clutter`，12 ms，`--move_xy 1.00 -0.60 --enable_avoidance`，主控 72 s | 进入 `SAFE_STAND` 并保持约 11.29 s，箱体侧翻且 XY 超差，放箱失败 |

- **手动门禁。** 两次均以 PTY 喂键，不传自动 Enter。LowState 同步后 0.802 / 0.801 s 提前按 Enter，均在 40/125 步打印 `[BLOCKED] PRE_HANGING ramp incomplete`。收到 2.5 s 整姿完成的 `[READY]` 后，分别在同步后 2.633 / 2.626 s 按 Enter，均经 `GROUND_VERIFY` 进入 `SEARCH_AND_STAND`。首次 `[ARMED]` 后分别等 3.0017 / 3.0015 s，再各按一次 `g`。两段各 150 个控制样本均保持站立，无提前搬运。
- **手动差异。** R11-1 打印 `[BLOCKED] Press 'g' ignored: waiting for box settled & [ARMED] in workspace.`，约 0.44 s 后重新提示 `[ARMED]`。未补按，继续站立约 60 s 后按 `o` 退出。全程箱子真值无位移，现有日志不足以判明哪项视觉稳定条件被重置。R11-1B 自按 `g` 到首个 `CARRY_ACTIVE` 样本约 12.43 ms，放箱后锁站约 2.51 s 再按 `o`。两次末态均为 `DAMPING_HOLD`，退出原因 `operator_o_key`。
- **阻尼抓包。** 分别从回环流量解码 7,720 / 2,793 条 LowCmd，序号连续、CRC 全通过。自 PTY 写入 `o` 至首个 29 路 `kp=0, kd=8.0` 包为 17.728 / 12.930 ms。该切换窗口内各有 2 / 1 条 `kp>0`，从首个阻尼包起至末包各 204 条，错误增益均为 0。
- **自动退出。** R11-2、R11-3 均使用 `--auto_enter_after_sec 0.8 --no_exit_prompt`，状态序列均为 `PRE_HANGING → GROUND_VERIFY → SEARCH_AND_STAND → CARRY_ACTIVE → SAFE_STAND`。到时以 `sim_max_sec_reached` 结束。阻尼日志对齐到仿真约 31.587 / 73.486 s，桥端 RX 看门狗分别在 31.812 / 73.712 s 锁存，发生在会话结束进入阻尼后。两次手动会话 RX 均未锁存。四次 `rx_post_latch_applied_nonzero_kp_steps` 均为 0。

### 21.4 黑匣子、落点及 S4 失败复核

逐局执行 `analyze_run_npz.py <run.npz> --sim_truth <truth.json>` 及其 `--json` 输出，按 `fsm_state == CARRY_ACTIVE` 另算搬运段。四次 LowState Age 的 p99 / max 均为 0 / 0 ms，TX Watchdog Trips / Write Fails 均为 0 / 0。全程及搬运段 Loop p99 均低于 20 ms，仍有个别超时步。

| 会话 | 步数 | FSM p99 ms | Loop p99 / max ms | 全程 ≥20 ms 步 | 搬运 p99 ms | 搬运 ≥20 ms / 步 | 踝高频抖动 ° | 规划请求 / 交付 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R11-1 | 3374 | 8.260 | 13.399 / 50.981 | 7 | — | — | 0.020 | 0 / 0 |
| R11-1B | 1165 | 8.074 | 13.582 / 29.027 | 4 | 15.254 | 4 / 669 | 0.088 | 28 / 28 |
| R11-2 | 1500 | 8.670 | 13.089 / 23.485 | 3 | 12.815 | 0 / 665 | 0.082 | 28 / 28 |
| R11-3 | 3597 | 10.491 | 16.358 / 29.686 | 17 | 15.388 | 10 / 2907 | 0.134 | 179 / 178 |

沿用第 19～20 节口径。只读仿真桥渲染位姿缓冲，3,954 帧、20 Hz，各次首末序号间无缺帧。蹲前取骨盆首次低于 0.62 m 之前，起箱前取箱心首次超过 0.16 m 之前，均统计箱心相对初始位置的最大水平位移。阻尼前取按 `o` 或自动退出阻尼日志前的最后一帧，桥端最终值来自 `summary_json`。R11-1 未起运，不计为放箱样本。

| 会话 | 蹲前 / 起箱前 cm | 阻尼前 XY cm / C2 ° | 桥端最终 XY cm / C2 ° | 主动最低骨盆 / 最高箱心 m | 障碍数 / 杂物接触子步 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| R11-1B | 0.00 / 2.22 | 3.85 / 7.33 | 3.85 / 7.33 | 0.4379 / 0.6886 | 0 / 0 |
| R11-2 | 0.00 / 3.99 | 10.25 / 0.23 | 10.25 / 0.23 | 0.4399 / 0.6811 | 0 / 0 |
| R11-3 | 0.00 / 4.13 | 15.74 / 5.06† | 18.63 / 59.50† | 0.4351 / 0.6798 | 4 / 0 |

- **接近与避障。** 三次起运均未采到蹲前脚底触箱，符合部署指南第 7.1 节蹲前位移 ≤4 cm 的参考线。20 Hz 几何回放可能漏掉短时接触。R11-3 搬运 2,907/2,907 步 `known_obstacles == 4`，全程 1,356 步记录绕行，桥端 `clutter_contact_substeps=0`。零杂物接触仍可伴随机器人碰到所搬纸箱。
- **S4 先侧翻，后碰箱。** 仿真 58.852 s 放箱时首次采到箱子触地，箱体已倾斜 75.49°。59.102 s 倾角超过 89°。61.902 s 水平误差 12.51 cm，61.952 s 几何回放采到右脚底及右腿碰箱，62.052 s 误差增至 15.74 cm。约 62.196 s 进入 `SAFE_STAND`，随后首个姿态样本误差 15.65 cm，倾角 89.98°。即使剔除退出阻尼造成的后续位移，仍超过指南第 7.2 节的 15 cm 参考线。
- **标 † 的 C2 只作原始读数。** 由箱体四元数计算箱顶法向与世界竖直方向的夹角，S4 阻尼前为 90.00°，箱心高度约 0.170 m，局部 X 轴近乎竖直。该轴在水平面的投影接近零，偏航计算接近奇异，不能据 5.06° 判定朝向通过。两次成功直行的阻尼前箱体倾角均约 0°，C2 均低于 15°。
- **为何仍能锁站。** S4 锁站时黑匣子 `goal_dist_xy_m` 约 0.0368 m，和仿真真值有明显差距。`policy_runtime.py` 的放箱锁存依据估计距离（默认阈值 0.55 m）、高度、速度、释放及站立条件，未直接检查箱体直立或 C2。建议优先复核放箱前的箱体倾斜与估计偏差、起身时右脚净空，以及手动等待期间的就绪状态变化，再复测放箱质量与首按成功率。

### 21.5 Stage A 空场上机前复核（2026-12-28，`a77e9f0`）

**S1 手动启停 2/2 通过。** 插电最佳性能，沿用 21.1 的零 PyTorch、四项单线程设置。直接运行 `python tests/test_sim2real_deployment.py`，未重定向 stdin，**9/9 PASS**。TC-08 落点 8.7 cm，TC-11 正常进入搬运，TC-12 覆盖深度毛刺、短时缺帧、连续移箱撤防和重新就绪。

原生 CycloneDDS 双进程（domain 1、`lo`、SHM），`straight --no_stl --noise_scale 1.0 --action_delay_ms 12.0`，主控 `--manual_start --move_xy 0.90 0.0 --ddim_steps 4`。两局提前 Enter 均被拦截，整姿完成后锁站。首次 `[ARMED]` 后均保持 200 步站立，无撤防，首按一次 `g` 即起运，自动 `SAFE_STAND` 约 3 s 后按 `o` 正常进入 `DAMPING_HOLD`。

| seed | 等待 / 首按到起运 | 蹲前位移 / 蹲前最小脚底间隙 cm | 起箱前位移 cm | 按 o 前 XY cm / C2 ° | Loop p99 全程 / 搬运 ms | 按 o 至首阻尼包 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 4.001 s / 12.38 ms | 0.00 / 6.09 | 3.35 | 10.07 / 5.22 | 17.034 / 16.418 | 3.070 |
| 43 | 4.002 s / 10.99 ms | 0.00 / 6.35 | 3.90 | 7.57 / 3.81 | 10.135 / 10.995 | 14.105 |

- 沿用 21.4 的蹲前和起箱前口径。20 Hz 共 1,068 帧，逐帧复核足底与箱体碰撞几何，蹲前均未见踢箱，位移 ≤4 cm。起箱前位移主要在手部接触后产生。采样间的瞬时接触无法排除。
- `analyze_run_npz.py` 两局 LowState Age p99 / max 均为 0 / 0 ms，TX WD 均为 0/0，RX 未锁存。按键至首阻尼包间分别有 0 / 2 条非零 kp 指令。自首阻尼包起分别 203 / 204 包，29 路均为 `kp=0, kd=8.0`，无异常回跳。阻尼后桥端最终 XY / C2 分别为 9.52 cm / 4.78°、7.27 cm / 3.45°。
- 原版 `build_g1_runner_bundle.py` 生成 `sim2real/dist/fusion-g1-runner-v35b.tar.gz`，**SHA-256** `ca02306cb74f1ba45a1c4bba85d56660003d8589c5236d68e29083b5f4c10d92`。清单 22/22，`tracker.onnx` 与 21.1 的 v3.5c 指纹一致，默认 `--manual_start`。源树外 `preflight`、`check` 通过。原包直接跑全套为 7/9，缺 TC-08、TC-11 的仿真依赖。在独立测试副本补入本提交的 `scripts/sim2sim/{__init__,scene_builder}.py`、`scripts/sim2real/virtual_g1_sim_bridge.py` 和 `sim2real/assets/CarryBoxUnified/box_spec.json` 后 9/9，原包未改。
- 本轮仅复核空场仿真，未重测 S4。PC2 尚未接入，机载阶段 0、Orin NX `trtexec` FP16、实机 R1～R6 和 B1～B3 均为 `PENDING_REAL`。

**同版独立复测（2026-12-28，`a77e9f0`，电池供电）。** 当前 i5-10210U / WSL2 环境，沿用上述零 PyTorch、单线程与原生 DDS 参数。原电源模式直跑 7/9（TC-03/04 期望搬运时处于 `SAFE_STAND`，TC-09 超预算）。切至 Windows 最佳性能后，未改代码、未重定向 stdin，直跑 **9/9 PASS**，含 TC-11 与 TC-12 的 `[ARMED]` 去抖回归。TC-08 落点 8.7 cm。

| seed | 等待 / 首按 g 到起运日志 | 蹲前位移 / 最小脚底间隙 cm | 起箱前位移 cm | 按 o 前 XY cm / C2 ° | Loop p99 全程 / 搬运 ms | 按 o 至首阻尼包 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 4.002 s / 7.05 ms | 0.00 / 11.17 | 3.38 | 8.97 / 2.39 | 31.465 / 31.365 | 5.056 |
| 43 | 4.002 s / 19.48 ms | 0.00 / 5.68 | 3.19 | 7.10 / 3.60 | 34.028 / 35.244 | 1.599 |

- **首按起运、自动锁站和阻尼切换 2/2，时延未达标。** 两局均无撤防，20 Hz 共 1,060 帧，蹲前均未见踢箱。`SAFE_STAND` 约 3 s 后按 `o`，至首阻尼包前分别有 1 / 0 条非零 kp，随后各 204 包均为 29 路 `kp=0, kd=8.0`。seed 42 阻尼后约 0.45、0.55 s 各一帧出现右膝和髋部与箱体接触。
- 两局搬运段 ≥20 ms 分别 23 / 30 步。LowState 时间戳重复 5 / 2 步，Age p99 均为 0 ms，最大 25.105 / 22.083 ms。TX WD 均 0/0，RX 未锁存。
- 重建 `fusion-g1-runner-v35b.tar.gz` 的 SHA-256 为 `981a2bec00641683b4daebaf85f82ce918cad3f9f2d001915716583e0851e66b`，清单 22/22、v3.5c 权重、默认 `--manual_start`、源树外 `preflight` 和 `check` 均通过。未测 S4。PC2 未连通，未分发，阶段 0、Orin NX FP16、R1～R6 与 B1～B3 仍为 `PENDING_REAL`。

## 22. 实机部署联调首轮实测（2026-12-28，Jetson Orin NX PC2 · 阶段 0 及 R1~R3）

本节仅记录真实 Unitree G1 EDU 实机及机载 PC2 实测结果；**未执行项全部保留 `PENDING_REAL`，未编造任何数据**。因 `R3` 落地站立出现 `Enter` 接管大迈步 + `0~5 s` 抖动，且 `cam=orbbec` 开启后出现 Python GIL 争用导致 `Loop p99` 逼近 20 ms 预算，经现场操作员确认（方案 1）：**暂停在 `R4` 之前**，先将实测证据、黑匣子指标与根因清单归档回传主开发机修复。

| 阶段 / 项 | 状态 | 关键实测结论 |
| :--- | :---: | :--- |
| 阶段 0：PC2 离线自检（`preflight` / `check` / 单测） | PASS | 零 PyTorch；`preflight` RC=0；`check --ddim_steps 4` PASS（`loop_compute_p99=8.581 ms`）；独立包单测 7/9 PASS（缺 `mujoco` / `virtual_g1_sim_bridge.py` 属预期） |
| 阶段 0：Orin NX `trtexec --fp16`（3 模型） | PASS | TensorRT 8.5.2，3/3 RC=0；`tracker` p99 `0.603 ms`、`obs_encoder` p99 `0.297 ms`、`denoiser` p99 `3.369 ms` |
| `R1.1`：`rt/lowstate` 只读探针 | PASS | 136 帧，Age p50/p99/max `0.00/0.00/0.00 ms`，`mode_machine=5`，`temp_max=43.0 °C` |
| `R1.2`：Mid-360S + `FAST-LIO2` UDP `28510` | PASS（经 relay） | 经 `glio_to_56b_relay.py` 做 `68B GLIO -> 56B <7d>` 及 `R_x(π)` 倒装共轭后，推车 `+X +0.113 m`、`+Y +0.112 m`、`+yaw +169.3°` |
| `R1.3`：Gemini 335 实景检箱 | PASS（无卷尺） | 静态复测 `10/10 top_rect`（`conf=0.85~0.91`，`pos_b≈[0.943~0.946, +0.048~+0.052, -0.705~-0.707] m`）；**现场无卷尺，距离误差未测** |
| `R2`：悬空上电与双急停（`o` / `L2+B`） | PASS (2/2) | `TX WD=0/0`、`Age=0.00/0.00 ms`、`Ankle Jitter=0.010° / 0.001°`、双急停正常锁存 `DAMPING_HOLD` |
| `R3`：落地站立、`c` 标定与延迟体检闸门 | **BLOCKED** | `c` 标定残差 `0.0726° / 1.43 mm` 且稳站 `+10 s` 后收敛极稳（`q_leg_std=0.06°~0.11°`）；但存在 `P0-1`（`Enter` 大迈步 + 0~5 s 抖动）与 `P0-2`（`cam=orbbec` GIL 争用致 12 步 ≥20 ms） |
| `R4` ~ `R6`（Stage A 空场搬箱） | `PENDING_REAL` | 未放行、未执行 |
| `B1` ~ `B3`（Stage B 杂物避障） | `PENDING_REAL` | 未放行、未执行 |

### 22.1 实机硬件与 PC2 运行环境

- **机器人与末端**：Unitree G1 EDU (29-DoF)，**实机装配为原厂橡胶手（非 Revo 2 灵巧手）**。
- **传感器**：
  - Orbbec Gemini 335（USB 3.20，VID:PID `2bc5:0800`，`iProduct Orbbec Gemini 335`，`iSerial CP088630007D`）；主控以 `--camera_source orbbec --camera_serial CP088630007D` 直连运行（`848×480 @ 30 fps`，`use_rgb_prior=True`）。
  - Livox Mid-360S（`192.168.123.120`，ping 平均 `0.780 ms`、丢包 `0%`），实机为倒装安装（原始点云地面检测 `{'valid': True, 'is_inverted': True, 'dominant_ground_z_m': 1.4170000553131104}`）。
- **PC2 主机与网络**：主机名 `ubuntu`，`Linux 5.10.104-tegra #8 SMP PREEMPT Mon Oct 19 10:05:21 CST 2026 aarch64`，L4T `R35 (release), REVISION: 3.1, DATE: Sun Mar 19 2023`，`NV Power Mode: MAXN (0)`；`eth0=192.168.123.164/24`，`wlan0=192.168.50.164/24`。
- **Python 环境**（`/home/unitree/fusion-venv/bin/python`）：Python `3.8.10`（`GCC 9.4.0`），`numpy 1.23.5`、`scipy 1.10.1`、`yaml 5.3.1`、`onnxruntime 1.19.2`（`['AzureExecutionProvider', 'CPUExecutionProvider']`）、`unitree_sdk2py`、`cyclonedds`、`pyorbbecsdk 2.1.3`、`tensorrt 8.5.2.2`、`cv2_installed: True`；**`torch: NOT_INSTALLED`**、`onnx: NOT_INSTALLED`、`mujoco: NOT_INSTALLED`。
- **部署包与权重校验**：独立部署包 `sim2real/dist/fusion-g1-runner-v35b.tar.gz` 基于提交 `081618b3491d`（代码基线 `a77e9f0`；`62225d7` 仅追加 21.5 文档，代码一致）打包：`23` 个文件、`53.46 MiB`、SHA-256 `8135c85c4775c73380507990fe52062a8461d485cbf23da866282c2fa68926a7`，`build_utc=2026-12-28T08:49:33Z`。PC2 `~/fusion-g1-runner` 下 `sha256sum -c SHA256SUMS` 为 **22/22 OK**，`tracker.onnx`（`26,643,782` bytes）SHA-256 严格等于 `9683697b77140235e5374cae15fe08699797a6ce9d77e863ba612fb3e616f231`。`~/fusion-g1-runner` 源码与配置全程未作任何修改。
- **机载服务与系统调优**：原 `g1-onboard-teleop.service` 处于 `activating (auto-restart)` 崩溃循环（`status=1/FAILURE`，`/dev/shm/` 为空），经操作员同意后已停至 `inactive`。`R2` 完成后、`R3` 实测前已按授权执行 `sudo jetson_clocks`（CPU 0–7 锁频 `Min=Max=Cur=1984000 kHz`，`WFI=0 c7=0`，GPU `918 MHz`，EMC `3199 MHz`，风扇 `pwm1=255`）及 `sudo sysctl -w net.core.rmem_max=26214400 net.core.wmem_max=26214400 net.core.rmem_default=8388608`。

### 22.2 阶段 0：PC2 离线自检与 TensorRT 8.5.2 FP16 实测

全程设置 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`（零 PyTorch 运行时）：

- `bash run_real.sh preflight`：`RC=0`，`[PREFLIGHT] Py3.8 AST: checked=13 ok=True`。
- `bash run_real.sh check --ddim_steps 4`：`RC=0` **PASS**（CPU ONNXRuntime）：
  - `tracker_p50_ms=2.917`、`tracker_p99_ms=3.073`（预算 `<6.0 ms`）
  - `generator_p50_ms=40.1`、`generator_p99_ms=42.57`、`generator_max_ms=42.64`（预算 `<120.0 ms`）
  - `astar_p50_ms=2.021`、`loop_compute_p50_ms=7.141`、`loop_compute_p99_ms=8.581`（预算 `<14.0 ms`）
  - 3 个 ONNX 均报 `trt85_safe=True | forbidden=[]`（因未安装 `onnx` 包，`opset=None`）。
- `tests/test_sim2real_deployment.py </dev/null`：**7/9 PASS**（`20.164 s`）：`TC-01`、`TC-02`、`TC-03/04`、`TC-05/06/07`、`TC-09`（`tracker_p50/p99=3.121/3.622 ms`，`generator_p50/p99/max=44.24/44.73/44.75 ms`，`astar_p50=2.152 ms`，`loop_compute_p50/p99=7.634/8.777 ms`）、`TC-10`（`ok=True recovered_rpy=(1.30, 5.52, 0.00)deg res_tilt=0.002deg res_h=-0.0mm`）、`TC-12` 通过；`TC-08`（`ERROR`: `ModuleNotFoundError: No module named 'mujoco'`）与 `TC-11`（`FAIL`: 独立部署包不含 `virtual_g1_sim_bridge.py`）属预期缺失。
- **`trtexec --fp16` 实测**（`/usr/src/tensorrt/bin/trtexec`，TensorRT `8.5.2`，引擎落盘 `~/fusion-g1-runner/sim2real/models/v35b_trt_fp16/`，日志存 `~/fusion-g1-runner/logs/stage0/`），**3/3 RC=0**：

| Engine 文件 | 体积 | Throughput (qps) | Latency min / mean / median / p99 / max (ms) | GPU Compute min / mean / median / p99 / max (ms) | 备注 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `tracker_fp16.engine` | 14M | 1717.59 | 0.561523 / 0.591344 / 0.59137 / 0.603394 / 0.621216 | 0.551819 / 0.580918 / 0.581055 / 0.59082 / 0.600342 | — |
| `obs_encoder_fp16.engine` | 1.4M | 4086.74 | 0.244385 / 0.265295 / 0.26416 / 0.297318 / 0.668335 | 0.223389 / 0.242973 / 0.242065 / 0.274307 / 0.327637 | CV `3.26485%` |
| `denoiser_fp16.engine` | 17M | 381.04 | 2.55499 / 2.60689 / 2.57764 / 3.36865 / 3.71523 | 2.53412 / 2.58352 / 2.55457 / 3.3513 / 3.69504 | CV `5.13604%` |

### 22.3 阶段 1（R1）：三大传感器只读空测（零电机指令）

- **`R1.1` `rt/lowstate`（3 s）**：**PASS**。有效读取 `136` 次，`age_ms p50=0.00 / p99=0.00 / max=0.00 ms`，`mode_machine=5`，`temp_max=43.0 °C (idx=22)`，静态 `imu_q≈[-0.993, -0.003, -0.023, -0.112]`、`rpy_deg≈(0.65, 2.54, 12.83)°`；只读 `CheckMode(auto_release=False)` 返回 `active_mode=ai(status=0,auto_release=False)`。
- **`R1.2` Mid-360S + `FAST-LIO2` UDP `28510`**：按方案 A 启动 PC2 既有 `~/sugar_orin_bridge/scripts/sim2real/orin_sensor_bridge.sh`（`AUTO_START_CAMERA=0 PC_IP=127.0.0.1 LIO_PORT=28511 ODOM_FRAME=imu ROS_DOMAIN_ID=42`，不碰相机、零电机指令）。实测发现 PC2 端 `fastlio_udp_bridge.py` 输出 68 字节 `<4sd7d` 包（含 `b"GLIO"` 头与时间戳），与 `deploy_g1_onboard.py` 预期 56 字节 `<7d>` 不匹配，且主控未消费 `inverted_roll_pi` 标定：
  - **直通转发初测**（`~/sugar_orin_bridge/glio_to_56b_relay.py`，`28511 -> 28510`，`124.20 s`，`1,243` 包，`10.00 Hz`，`age=0.0 ms`）：前推 `Peak |dX|=+0.080 m`（`t=56.02 s`），左移 **`Peak |dY|=-0.212 m`（`t=42.12 s`，反号）**，`dZ∈[-0.036, +0.003] m`。
  - **施加精确 `R_x(π)` 共轭后复测**（`p_W=(px,-py,-pz)`、`q_W=(qw,qx,-qy,-qz)`，`143.10 s`，`1,432` 包，`10.00 Hz`，`age=0.0 ms`）：**PASS**——前推 `Peak |dX|=+0.113 m`（`t=66.66 s`，`dpos=[0.113, 0.032, 0.008]`，`dyaw=+16.7°`），左移 `Peak |dY|=+0.112 m`（`t=71.93 s`，`dpos=[0.016, 0.112, 0.001]`，`dyaw=+11.3°`），原地逆时针左转 `Peak |dYaw|=+169.3°`（`t=83.34 s`，`dpos=[0.010, 0.031, 0.013]`）。稳态 CPU 占用：`livox 20.4%`、`fastlio_mapping 20.2%`、`fastlio_udp_bridge 8.9%`（后续降至 `5.6%`；启动前 5 s 峰值曾达 `644%`）、`glio_relay 0.2%`。
- **`R1.3` Gemini 335（`CP088630007D`，`848×480 @ 30 fps`，`use_rgb_prior=True`）**：
  - 初次采样（纸箱尚在摆放调整）：`valid_depth_pct=99.9%`；`LIVE_Q_IMU` 地面 `(True, 5.62°, +0.0131 m)`，`#0~#3` 无检出、`#4~#9` 为 `top_clipped`；`ZERO_Q_MANUAL` `#3~#9` 为 `top_rect`（`conf=0.93~0.98`，`pts=635~669`，`pos_b≈[1.247, 0.177, -0.688] m`，`col_ratio=1.00`）。
  - 静态复测：`valid_depth_pct=99.7%`；`LIVE_Q_IMU`（`pelvis_h=0.767 m`、`z_floor_torso=-0.811 m`）地面 `(True, 5.67°, +0.0156 m)`，**10/10 `top_rect`**（`conf=0.85~0.91`，`pts=985~1014`，`col_ratio=1.00`，`pos_b≈[0.943~0.946, +0.048~+0.052, -0.705~-0.707] m`，`xy_m=0.944~0.948 m`，`yaw_deg=91.8°~98.3°`）；`ZERO_Q_MANUAL` 地面 `(True, 4.20°, -0.0081 m)`，10/10 `top_rect`（`conf=0.87~0.95`，`pos_b≈[0.948~0.951, +0.050~+0.052, -0.705~-0.706] m`，`yaw_deg=91.6°~95.0°`）。**注：现场未配备卷尺，卷尺距离误差未实测。**

### 22.4 阶段 2（R2）与阶段 3（R3）黑匣子实测汇总

注：`R3` 首次尝试（约 `17:40`）完成 `c` 键 3 帧中值标定并写入 `~/fusion-g1-runner/sim2real/configs/gemini335_calib.yaml`（`calib_delta_rpy_deg: [1.2332, 5.0728, 0.0]`，`verified_tilt_err_deg: 0.0726`，`verified_height_err_mm: 1.43`，`num_inliers: 14362`，`updated_unix_sec: 1798450808.69`），但该局未走 `o -> Enter` 退出流程，未生成 `run.npz`。后续保留的 4 份实机黑匣子汇总如下：

| Session (`run.npz`) | 阶段 / 触发 | 步数 / 时长 | 状态轨迹 | `jetson_clocks` / 相机 | FSM p50/p99/max (ms) | Loop p50/p99/max (ms) | ≥20 ms 步数 | Age p99/max (ms) | TX WD/Fail | max qd (rad/s) / err (rad) | Ankle Jitter (°) | `temp_max` (°C) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: |
| `session_20261228-173455` | `R2`（终端 `o`） | 1682 / 33.62 s | `PRE_HANGING(1681)→DAMPING_HOLD(1)` | 否 / 无视觉 | 0.71 / 1.80 / 8.82 | 7.17 / 17.40 / 20.68 | — | 0.00 / 0.00 | 0/0 | 0.70 / 0.156 | 0.010 | 43.0 |
| `session_20261228-173556` | `R2`（遥控 `L2+B`） | 1063 / 21.24 s | `PRE_HANGING(1062)→DAMPING_HOLD(1)` | 否 / 无视觉 | 0.71 / 1.73 / 8.88 | 7.36 / 17.30 / 18.79 | 0 | 0.00 / 0.00 | 0/0 | 0.48 / 0.147 | 0.001 | 42.0 |
| `session_20261228-174908` | `R3`（`GROUND_VERIFY`） | 3879 / 77.56 s | `PRE_HANGING(2225)→GROUND_VERIFY(1653)→DAMPING_HOLD(1)` | 是 / `vision_ms=0` | 0.41 / 6.46 / 9.91（GV `5.49/6.65/9.91`） | 3.75 / 10.75 / 15.75（GV `8.79/11.11/15.75`） | 0 | 0.00 / 0.00 | 0/0 | 3.12 / 0.889 | 0.018 | 42.0 |
| `session_20261228-175558` | `R3`（`SEARCH_AND_STAND`） | 3241 / 64.81 s | `PRE_HANGING(1303)→GV(6)→SEARCH(1931)→DAMPING_HOLD(1)` | 是 / `orbbec` `CP088630007D` | 5.91 / 13.03 / 14.69（SEARCH `7.21/13.19/14.69`） | 9.82 / 19.27 / 22.16（SEARCH `12.29/19.60/22.16`） | **12** | 0.00 / 0.00 | 0/0 | 3.10 / 0.913 | 0.017 | 41.0 |

补充明细：
- `R2` 两局在开启 `jetson_clocks` 前 `read/kin_vis/fsm p99` 分别为 `9.22/14.18/1.81 ms`（`173455`、`operator_o_key`）与 `9.29/14.06/1.73 ms`（`173556`、`remote_L2_B`）；开启 `jetson_clocks` 后 `174908` `GROUND_VERIFY` 段 `read/kin_vis p99` 降至 `1.20/3.39 ms`。
- **`session_20261228-174908`（无视觉）**：`pelvis_z_m` 在 GV 为 `0.726/0.750/0.757 m`。按 `Enter` 前一帧（`idx=2224`）：`L/R knee=+45.6°/+44.7°`（指令 `+38.3°`），`L/R ankleP=-35.4°/-34.4°`（指令 `-20.8°`，承重下垂 `-14.6°/-13.6°`），`W_pitch=-5.2°`。`Enter` 后分窗稳定性：`+0..2 s` `q_leg_std_max=7.48° / ank_d2 p95=0.369°`，`+2..5 s` `4.58° / 0.252°`，`+5..10 s` `0.69° / 0.009°`，`+10..20 s` `0.07° / 0.002°`，`+20..25 s` `0.30° / 0.002°`，`+25..33 s` `0.41° / 0.005°`。稳态 `q_cmd` FFT 主峰位于髋/膝/踝俯仰/腰部 `2.0~2.3 Hz`。
- **`session_20261228-175558`（`cam=orbbec`，`already_debug_mode`，`--move_xy 0.90 0.0`）**：`GC collections (gen0/1/2)=[11, 0, 0]`；`SEARCH_AND_STAND` 段 `read/kin_vis p99` 升至 `6.09/9.45 ms`，`vision_ms` 非零 `370/1931` 步（`p50/p99/max=68.12/97.71/122.36 ms`）；`obj_pos_b` `1931/1931` 非零，`p50=[0.796, +0.481, -0.573] m`、`std=[0.043, 0.066, 0.010] m`，`fusion_state={'VISION_TRACK': 1931}`，`obstacles=0`，`pelvis_z_m` 为 `0.723/0.750/0.751 m`。终端日志两次出现 `[ARMED]`，并分别伴随 `[DISARMED] Box shifted > 0.10m for 3 frames` 与 `[DISARMED] Box lost from view for 6 frames`（观察期内箱体移动/离场）。按 `Enter` 前一帧（`idx=1302`）：`L/R knee=+44.6°/+43.3°`（误差 `+6.3°/+5.0°`），`L/R ankleP=-37.5°/-35.5°`（误差 `-16.7°/-14.7°`），`W_pitch=-6.5°`。`Enter` 后分窗稳定性：`+0..2 s` `11.70° / 0.368°`，`+2..5 s` `3.07° / 0.181°`，`+5..10 s` `1.07° / 0.057°`，`+10..15 s` `0.11° / 0.003°`，`+15..20 s` `0.06° / 0.002°`，`+20..30 s` `0.26° / 0.002°`，`+30..45 s` `0.16° / 0.003°`。稳态（`+5 s..end`）`q_cmd` FFT：`RhP 2.7 Hz/1.87° (p2p 31.1°)`、`Lk 2.3 Hz/1.00°`、`Rk 2.3 Hz/0.86°`。

### 22.5 现场异常根因剖析与待主开发机修复清单

- **`P0-1`：`Enter` 接管大迈步 + `0~5 s` 抖动（双因子叠加，现场三连复现）**
  - **因子 A（`PRE_HANGING` 开环下垂）**：吊绳放松落地等待按 `Enter` 时，`PRE_HANGING` 开环 PD 踝刚度（`kp=28.5 Nm/rad`）在整机自重下产生 `-14.6° ~ -16.7°` 踝俯仰下垂（膝偏 `+5.0° ~ +6.3°`，腰俯仰 `-5.2° ~ -6.5°`）。
  - **因子 B（`v3.5c` `tracker.onnx` 零历史右腿前迈偏置）**：在本地 WSL2 隔离环境下直接对 `v3.5c` `tracker.onnx` 做冷启动测试，即便在 **100% 理想 `default_q`、水平 `proj_g=[0,0,-1]`、`qd=0`、`hist_actions=0`、`obj=[0,0,0]`** 输入下，6 步（`0.10 s`）内策略仍输出 `LhP=-0.257, Lk=+0.767, RhP=-0.598, Rk=+0.772`（`max|qc-def|=0.286 rad`，右腿明显前迈）；给定 `obj=[0.9,0,-0.6]` 时 `LhP=-0.133, RhP=-0.532`；给 `±2.5°` 俯仰时 `RhP=-0.592 / -0.605`；代入实机下垂 `q_sdk[2224]` + `+2.5°` 俯仰后放大至 `LhP=+0.087, RhP=-0.959, Rk=+1.026`（`max|qc-def|=0.647 rad`）。实机 `174908` / `175558` 的 `+0..2 s` 峰值 `qd=3.12 / 3.10 rad/s`，但 `+10 s` 后自然收敛至 `q_leg_std=0.06°~0.11°`、`ank_d2 p95=0.002°~0.003°`（`175558` `+0..10 s` 交叉相关滞后：`L_ankP=0 ms (r=0.879)`、`R_ankP=20 ms (r=0.522)`、`R_knee=80 ms (r=0.606)`、`L_hipP/L_knee/R_hipP=140 ms`，体现带载阶跃响应）。
  - **修复方向**：核查 `PRE_HANGING` 落地增稳/站立过渡或接管平滑斜坡（避免零历史骤切直接送出大幅迈步），并评估基于原厂橡胶手（非 Revo 2）实机条件与 35° 相机支架 / Mid-360S 布局进行 `v3.5d` Tracker 微调以消除零历史前迈偏置。
- **`P0-2`：`cam=orbbec` 直连线程导致 Python GIL 争用**
  - `deploy_g1_onboard.py:381,634,2978` 中 `GeminiLiveVisionAdapter.start_async()` 仅对 `ShmGemini335Reader` 启动独立 `multiprocessing` 子进程；直连 `orbbec` 运行于后台线程（`vision_ms p50/p99/max=68.12/97.71/122.36 ms`），致使 `SEARCH_AND_STAND` 段 `compute_ms p99` 从 `6.65` 升至 `13.19 ms`、`Loop p99` 从 `11.11 ms`（`0` 步 ≥20 ms）恶化至 `19.60 ms`（**`12` 步 ≥20 ms**，`max=22.16 ms`）。
  - **修复方向**：将 `orbbec` 采集与深度感知也隔离子进程（或提供独立 SHM 守护进程），消除主控 50 Hz 回路 GIL 争用。
- **`P1-3`：`FastLioUdpReceiver` 协议与倒装标定未闭环**
  - `deploy_g1_onboard.py:1675,1730` 的 `_parse_packet()` 仅解析 `data[:56]` 的 `<7d>`（或 JSON），未原生支持 PC2 `fastlio_udp_bridge.py` 输出的 68 字节 `GLIO`（`<4sd7d`），也未调用 `Mid360WorldMapper.calibrate_startup_world()` 应用 `inverted_roll_pi=true`。目前仅靠 PC2 端临时中继 `~/sugar_orin_bridge/glio_to_56b_relay.py`（`28511 -> 28510`）绕行。
  - **修复方向**：在 `FastLioUdpReceiver` 中原生兼容 68B `GLIO` 并接入 `Mid360WorldMapper` `R_x(π)` 倒装标定。
- **附加配置差异**：`sim2real/configs/g1edu_u2_v6_v35b.yaml:80-81` 写明 `width: 424, height: 240`，而 `deploy_g1_onboard.py:2914-2916` 硬编码 `OrbbecGemini335D2CReader(width=848, height=480, ...)`，建议统一读配置或显式对齐文档。
- **PC2 原始黑匣子保留路径**（供需要时回传深挖）：
  - `~/fusion-g1-runner/logs/sim2real/session_20261228-173455/run.npz`
  - `~/fusion-g1-runner/logs/sim2real/session_20261228-173556/run.npz`
  - `~/fusion-g1-runner/logs/sim2real/session_20261228-174908/run.npz`
  - `~/fusion-g1-runner/logs/sim2real/session_20261228-175558/run.npz`

### 22.6 实机未执行项（`PENDING_REAL`）

- `R1.3` 卷尺实测距离误差（现场无卷尺）：`PENDING_REAL`
- `R4`（Stage A 空场直行 `0.90 m` 搬箱）：`PENDING_REAL`
- `R5`（`90°` 箱与斜向目标）：`PENDING_REAL`
- `R6`（持箱 `p` 锁臂暂停续搬与换位重捕）：`PENDING_REAL`
- `B1` ~ `B3`（Stage B 杂物避障，须在 Stage A 全部通过且获操作员批准后方可启动）：`PENDING_REAL`

---

## 23. 面向实机 Section 22 阻塞项（P0-1 / P0-2 / P1-3）的纯代码修复与回归（2026-12-28）

> 本次修复**无需重训权重**（沿用 `v3.5c` 延迟 DR 微调版 `tracker.onnx`，SHA-256 仍为 `9683697b77140235e5374cae15fe08699797a6ce9d77e863ba612fb3e616f231`），同时确认训练、运动学与仿真末端已 100% 对齐 **Unitree G1 原厂橡胶手**（`left/right_rubber_hand`，单手 `0.170 kg`，非 Revo 2 灵巧手）。

### 23.1 逐项根因修复清单

1. **`P0-1`（`Enter` 站立接管大迈步 + `0~5 s` 抖动）—— 控制与观测侧双点根治（无需先训 `v3.5d`）**：
   - **修复 1A（空手站立中性远场锚点）**（`scripts/sim2real/policy_runtime.py`）：根因之一是 `GROUND_VERIFY` / 空手站立（`active_carry=False` 且非持箱暂停）时喂入 `obj_pos_b=[0,0,0]`（`d_xy=0 < d_in=0.60 m`），绕过了 `tracker.onnx` 内部的 `empty_obj_mask` 远场屏蔽，导致策略误判箱子卡在骨盆 `0 m` 处；现强制在空手站立态输入与训练一致的中性远场锚点 `[0.85, 0.0, -0.55]` + `I_6d`（`alpha=1.0`）。
   - **修复 1B（`PRE_HANGING` 落地防下垂刚度 + 阻尼俯仰微调）**（`scripts/sim2real/deploy_g1_onboard.py`、`sim2real/configs/g1edu_u2_v6_v35b.yaml`）：根因之二是 `PRE_HANGING` 开环落地踝刚度仅 `28.5 Nm/rad`，自重承重下垂 `-15° ~ -16.7°`；现随 2.5 s 斜坡平滑提升落地保持刚度（踝 `kp=75 / kd=5.0`、膝 `175 / 5.5`、腰 `200 / 6.0`）并叠加限幅阻尼俯仰微调 `clip(0.035 + 0.80*pitch + 0.12*gyro_y, -0.08, +0.14)`，按 `Enter` 后切回标准 RL 增益。
   - **闭环 MuJoCo 落地复现对照（`16 ms` 延迟、无吊绳承重 `1.5 s` 后按 `Enter`）**：
     - 修复前（旧刚度 + `obj=[0,0,0]`）：`0~2 s` 腿标准差 `15.78°`、`maxFootZ=1.034 m`（失稳大迈步/摔倒）；
     - 修复后（防下垂刚度/俯仰微调 + 中性锚点）：接管前 `prePit=+1.3°`、`ankSag=-3.2°`，接管后 `0~2 s` 腿标准差降至 **`3.18°`**、`2~5 s` 降至 **`0.35°`**、`5~7 s` 降至 **`0.01°`**、`maxQd=1.88 rad/s`、**`maxFootZ=0.048 m`（双脚贴地零迈步）**、`minPZ=0.732 m`。
   - *注*：仅当实机复测 `R3` 在本纯代码修复后仍出现肉眼不可接受的初始右腿偏置时，再启动 `v3.5d` 服务端微调。
2. **`P0-2`（`--camera_source orbbec` 线程 GIL 争用）**：
   - 将 `deploy_g1_onboard.py` 的 `_shm_vision_worker_proc` 泛化为 `_vision_worker_proc(source_kind, ...)`，新增可序列化 `OrbbecCameraConfig`，使 **`--camera_source orbbec` 与 `--camera_source shm` 均在独立 `multiprocessing`（`spawn`）子进程内完成取流、D2C 对齐与 `DepthBoxEstimator` 聚类**（启动 TX 前完成子进程握手校验，彻底消除主控 50 Hz 回路的 Python GIL 争用）。
3. **`P1-3`（`FastLioUdpReceiver` 原生支持 68B `GLIO` 与 `R_x(π)` 倒装共轭）**：
   - 在 `FastLioUdpReceiver._parse_packet_with_meta()` 中原生支持 PC2 `fastlio_udp_bridge.py` 输出的 68 字节 `GLIO`（`<4sd7d`），并在 `inverted_roll_pi=True` 时自动施加 `conjugate_rx_pi_se3()`（`p=(px,-py,-pz), q=(qw,qx,-qy,-qz)`），**不再依赖外部 `glio_to_56b_relay.py` 中继**；同时保持 56 字节 `<7d>`（Sim2Sim 与预共轭流）和 JSON 100% 兼容，新增 `--lio_inverted_roll_pi {auto,true,false}` 开关。
4. **配置对齐与 TensorRT 评估**：
   - `sim2real/configs/g1edu_u2_v6_v35b.yaml` 显式对齐 `orbbec_width=848, orbbec_height=480`（与 `width=848, height=480` 标定内参一致）与 `shm_width=424, shm_height=240`，`deploy_g1_onboard.py` 改为读取配置文件分辨率（移除硬编码）。
   - **TensorRT 评估**：在 Orin NX 开启 `jetson_clocks` 且消除视觉 GIL 后，CPU ONNXRuntime 实测 `FSM Compute p99=6.65 ms`、`Loop p99=11.11 ms`（`0` 步 ≥20 ms），已具备近 2 倍实时余量且零 CUDA Context 并发风险；故当前保持 CPU ORT 为默认，已编译的 3 个 `trtexec --fp16` 引擎保留为后续 Stage B 备选。

### 23.2 本机严格零 PyTorch 回归验证结果

- `tests/test_sim2real_deployment.py`：**9/9 PASS**（`30.17 s`，含新增 `TC-12` 第 21 项 `P0-1` 中性站立与 `PRE_HANGING` 防下垂、第 22 项 `P1-3` 68B `GLIO` + `R_x(π)` 正负号与 56B 兼容、第 23 项 `P0-2` `orbbec` 独立子进程 IPC 回归）；`TC-08` 落点 `4.2 cm`，`TC-11` 双进程 `fsm_p99=5.14 ms / loop_p99=7.36 ms / ls_age_max=0.0 ms / wd=0`。
- `orin_check.py --mode all --ddim_steps 4`：**PASS**（`Py3.8 AST: checked=14 ok=True`，`tracker_p99=2.349 ms`、`generator_max=19.30 ms`、`loop_compute_p99=5.99 ms`，3 个 ONNX 均为 `opset=16 / trt85_safe=True`）。
- 本地双进程 `--manual_start` 完整搬箱回归（`S1@12ms`）：完整通过 `PRE_HANGING → GROUND_VERIFY → SEARCH_AND_STAND [ARMED] → CARRY_ACTIVE → SAFE_STAND → DAMPING_HOLD`，`FSM p99=5.33 ms`、`Loop p99=7.91 ms`、`LowState Age p99=0.00 ms`、`TX WD=0/0`、`Min Carry Goal Dist=1.6 cm`。
- **实机待复测项（`PENDING_REAL`）**：PC2 拉取新提交重新打包后，复测 `R1.2`（去掉中继直连 68B `GLIO` 端口 `28510`）、`R3`（`Enter` 站立接管大迈步消除 + `--camera_source orbbec` 独立子进程 `Loop p99 < 14 ms / 0 步 ≥20 ms`），通过后解锁 `R4 ~ R6`。

## 24. 实机部署联调第二轮实测（2026-12-28，提交 `0845bf2` · 阶段 0、R1.2、R3 全绿通过及 R4 深蹲杆臂根因定位）

本节仅记录基于提交 `0845bf240bfb` 的真实 Unitree G1 EDU (29-DoF，**原厂橡胶手，非 Revo 2**) 与 Jetson Orin NX PC2 实测结果；**未执行/未通过项均严格标注，未编造任何数据**。本轮已全面验证 Section 23 三项修复（`P0-1`、`P0-2`、`P1-3`）生效，阶段 0、`R1.2`、`R3-A`、`R3-B` 全部满分通过；但在 `R4` 实机搬箱中精确捕获到仿真不可见的 `P0-4`（Mid-360S `0.41618 m` 杆臂未扣除导致深蹲时产生 `33.8 cm` 目标距离系统偏差）与 `P1-5`（深蹲近景 `vision_ms` 飙升至 `138~369 ms`），经操作员同意暂停在 `R4` 归档回传主开发机修复。

| 阶段 / 项 | 状态 | 关键实测结论 |
| :--- | :---: | :--- |
| 阶段 0：PC2 `orin_check.py --mode all --ddim_steps 4` | PASS | `RC=0`，零 PyTorch，`Py3.8 AST: checked=13 ok=True`，`loop_compute_p99=7.864 ms`（`<14.0`），3 ONNX `trt85_safe=True` |
| `R1.2`：原生 68B `GLIO` 直连 UDP `28510`（无中继） | PASS | 停用 `glio_to_56b_relay.py` 与相机 HTTP 服务；`10.00 Hz`、`fmts=['glio68']`、`inv_rx_pi=True`；机体系 `+X/+Y/+yaw` 全正号 |
| `R3-A`：无视觉落地站立（`session_20261228-195855`） | PASS | `Enter` 前踝下垂由 `-14.6°/-13.6°` 降至 `-5.5°/-5.1°`，`+0..2 s` `q_leg_std=1.41°`（零迈步），`+2..5 s` `0.00°`，`GV Loop p99=9.83 ms`（`0` 步 ≥20 ms） |
| `R3-B`：`orbbec` 独立子进程（`session_20261228-200334`） | PASS | `SEARCH Loop p99=12.65 ms`、`max=14.18 ms`（**`0` 步 ≥20 ms**）；`vision_ms p50/p99=38.85/45.36 ms`；箱位末 10 s `std=[0.92, 0.74, 0.82] cm` |
| `R4 #1`：`90°` 横摆误测（`session_20261228-200955`） | 碰箱退出 | `CARRY` `4.52 s`，`Loop p99=13.68 ms`（`0` 步 ≥20 ms）；因 `34 cm` 边朝向机器人（`90°` 横摆），策略主动左转绕边并在 `t=4.18 s` 碰滑箱子 `+24.4 cm` |
| `R4 #2`：`0°` 正摆实测（`session_20261228-203911`） | **BLOCKED** | 直线走近极稳，`CARRY` `8.92 s`，`Loop p99=13.19 ms`（`0` 步 ≥20 ms）；因 **`P0-4` Mid-360S `0.41618 m` 杆臂误差**（`gd: 0.925→0.587→0.916 m`）叠加 **`P1-5` 近景视觉 `138~369 ms`**，双掌短 `10~15 cm` 抓空边缘 |
| `R4` 完搬 / `R5` / `R6` / `B1` ~ `B3` | `PENDING_REAL` | 未通过 / 未执行 |

### 24.1 部署包更新与阶段 0 快速自检（`0845bf240bfb`）

- **打包与 PC2 原地同步**：本地仓库对齐 `origin/v2-speed-opt`（`0845bf240bfb`，已核对 `8719969..d6913a2` 无差异），生成 `fusion-g1-runner-v35b.tar.gz`（`23` 文件、`53.46 MiB`、`56,059,994` bytes、SHA-256 `9c8fea40562ea68638f79b7da2970327b09175337188ad47be50e6559fd15fca`）。原地解压至 PC2 `~/fusion-g1-runner`（完整保留 `gemini335_calib.yaml`、`v35b_trt_fp16/` 与历史 `logs/sim2real/`）：
  - `REVISION.txt`：`bundle=fusion-g1-runner-v35b`、`git_head=0845bf240bfb`、`build_utc=2026-12-28T11:50:43Z`；
  - `sha256sum -c SHA256SUMS`：**22/22 OK**；
  - `tracker.onnx` SHA-256：`9683697b77140235e5374cae15fe08699797a6ce9d77e863ba612fb3e616f231`（未重训，保持一致）；
  - 系统状态：`jetson_clocks` 锁频（`cpu0_min=cpu0_cur=1984000 kHz`）、`net.core.rmem_max=26214400`、`torch_spec=None`（零 PyTorch）。
- **`orin_check.py --mode all --ddim_steps 4`（单线程环境变量）**：**`RC=0` PASS**（`[PREFLIGHT] Py3.8 AST: checked=13 ok=True`，独立部署包不含 `virtual_g1_sim_bridge.py`）：
  - `tracker_p50_ms=2.326`、`tracker_p99_ms=2.539`（预算 `<6.0 ms`）
  - `generator_p50_ms=34.18`、`generator_p99_ms=34.84`、`generator_max_ms=34.85`（预算 `<120.0 ms`）
  - `astar_p50_ms=2.045`、`loop_compute_p50_ms=6.51`、`loop_compute_p99_ms=7.864`（预算 `<14.0 ms`）
  - 3 个 ONNX 均报 `trt85_safe=True | forbidden=[]`（PC2 未装 `onnx` 包故 `opset=None`）。

### 24.2 `R1.2` 复测：原生 68B `GLIO` 直连 UDP `28510`（彻底停用旧中继）

- 停掉 PC2 原默认运行的 `orin_gemini335_http_server`（占 65% CPU 且抢占 USB 相机）及指向 `192.168.123.222` 的旧桥接进程；确认无 `glio_to_56b_relay.py` 运行。
- 以 `AUTO_START_CAMERA=0 PC_IP=127.0.0.1 LIO_PORT=28510 ODOM_FRAME=imu ROS_DOMAIN_ID=42` 重启 `~/sugar_orin_bridge/scripts/sim2real/orin_sensor_bridge.sh`（原始点云 `{'valid': True, 'is_inverted': True, 'dominant_ground_z_m': 1.350000023841858}`）。
- **3 s 只读静态探针**（直接调用新版 `FastLioUdpReceiver(host="127.0.0.1", port=28510, inverted_roll_pi=True)`）：`rx_count=30`、`elapsed=3.000 s`、`lio_hz=10.00 Hz`、`last_fmt='glio68'`、`inv_rx_pi=True`、`age_ms p50/p99/max=39.99/79.99/79.99 ms`，静置 `pos=(-0.0011, +0.0193, -0.0128) m`、`yaw_deg=-0.15°`。
- **推车正负号复测**（`n=666`、`elapsed=66.60 s`、`lio_hz=10.00 Hz`、`fmts=['glio68']`、`age_ms p50/p99/max=0.00/0.00/0.00 ms`、`dZ∈[-0.015, +0.033] m`，因初始扶正吊绳先顺转约 `-60°`，按瞬时朝向机体系校验）：
  - **前推**（`t=20.8~22.8 s`，峰值 `t=21.66 s`）：`dp_body=(+0.081, -0.015) m` → **`+X` 正确**；
  - **左移**（`t=23.5~27.6 s`，双峰 `t=24.66 / 27.06 s`）：`dp_body=(+0.008, +0.106) m`、`(-0.030, +0.108) m` → **`+Y` 正确**；
  - **原地逆时针左转**（`t=27.96~31.86 s`）：`dyaw` 由 `-75.7°` 单调增至 `+111.2°`（净增 **`+186.9°`**）→ **`+yaw` 正确**。
  - 稳态 CPU（连续运行 ~8 分钟后）：`livox 9.0%`、`fastlio_mapping 7.7%`、`fastlio_udp_bridge 1.4%`。

### 24.3 `R3-A` / `R3-B` 落地站立与独立子进程视觉复测（全绿 PASS）

| 指标 | `R3-A` `195855`（无视觉，对照 `174908`） | `R3-B` `200334`（`orbbec` 子进程，对照 `175558`） |
| :--- | :--- | :--- |
| 步数 / 时长 / 状态序列 | `1265`（`25.28 s`），`PRE_HANGING(603)→GV(661)→DAMPING_HOLD(1)` | `3793`（`75.84 s`），`PRE_HANGING(1065)→GV(18)→SEARCH(2709)→DAMPING_HOLD(1)` |
| 退出原因 / `Age` / `TX WD` / `temp_max` | `operator_o_key` / `0.00 ms` / `0/0` / `41.0 °C` | `operator_o_key` / `0.00 ms` / `0/0` / `41.0 °C` |
| `Enter` 前 `L/R ankP` 下垂 / `W_pitch` | **`-5.5° / -5.1°` / `+1.5°`**（原 `-14.6°/-13.6° / -5.2°`） | **`-6.2° / -6.2°` / `+1.3°`**（原 `-16.7°/-14.7° / -6.5°`） |
| `Enter` 前 `L/R knee` 下垂 | `+2.3° / +3.1°`（实测 `L/R ankP=-21.1°/-20.6°`） | `+3.9° / +2.7°`（实测 `L/R ankP=-22.0°/-21.9°`） |
| `+0..2 s` `q_leg_std` / `ank_d2 p95` / `max\|qd\|` | **`1.41° / 0.063° / 0.68 rad/s`**（原 `7.48° / 0.369° / 3.12`） | **`1.80° / 0.086° / 1.07 rad/s`**（原 `11.70° / 0.368° / 3.10`） |
| `+2..5 s` / `+5..10 s` / `+10..20 s` `q_leg_std` | **`0.00°` / `0.04°` / `0.09°`**（`ank_d2=0.001°`） | **`0.09°` / `0.06°` / `0.06°→0.01°`**（`ank_d2=0.001°`；`+20..30s 0.44°`） |
| `pelvis_z_m`（min / p50 / max） | `0.7500 / 0.7549 / 0.7557 m` | `0.7446 / 0.7511 / 0.7600 m` |
| FSM Compute `p50/p99/max`（目标段） | GV `5.14 / 5.99 / 6.24 ms`（ALL `5.05/5.94/6.24`） | SEARCH `5.74 / 7.16 / 7.97 ms`（ALL `5.59/7.08/7.97`） |
| Loop Total `p50/p99/max`（目标段） | GV **`8.42 / 9.83 / 10.35 ms`**（**`0` 步 ≥20 ms**） | SEARCH **`9.98 / 12.65 / 14.18 ms`**（**`0` 步 ≥20 ms**；原 `19.60 ms / 12 步`） |
| `vision_ms`（nz / p50 / p99 / max） | `0.00 / 0.00 / 0.00 ms` | `446/2709` **`38.85 / 45.36 / 55.87 ms`**（原 `68.12/97.71/122.36`） |
| `Ankle Jitter` / `max qd` / `max err` | `0.008°` / `1.15 rad/s` / `0.531 rad` | `0.005°` / `1.10 rad/s` / `0.544 rad` |

- `R3-B` 中 `obj_pos_b` 全程 `2709/2709` 非零（ALL `p50=[1.1063, 0.1683, -0.5286] m, std=[0.0184, 0.0166, 0.0080] m`；末 500 帧 `p50=[1.1051, 0.1618, -0.5277] m, std=[0.0092, 0.0074, 0.0082] m`），`SEARCH fusion_state={'VISION_TRACK': 2709}`，`known_obstacles=0`。
- `R3-A` 测前确认 `CheckMode` 为 Debug（`name=''`）、`mode_machine=5, mode_pr=0`、`temp_max=40 °C`。

### 24.4 `R4` 空场直行 `0.90 m` 搬箱两局实测与 8 列审计

- **纸箱实测参数**：`0.34 × 0.30 × 0.28 m`，实重约 **`0.65 kg`**（无额外配重）。
- **中间未起运会话说明**：`session_20261228-200637`（`731` 步）、`200705`（`646` 步）为测试准备中按 `o` 退出；`203003`（`961` 步）、`203132`（`3745` 步）、`203239`（`2281` 步）因 PC2 端 `livox` 驱动异常退出导致 `UDP 28510` 断流（`lio_age=9999 ms`），卡在 `GROUND_VERIFY` 无法进入 `SEARCH_AND_STAND`（期间 `c` 键标定更新 `gemini335_calib.yaml` 为 `[2.0512, 5.4479, 0.0]`、残差 **`0.0568° / 3.01 mm`**、`num_inliers=16921`）。重启 `orin_sensor_bridge.sh` 后恢复正常；`livox.log` 末尾无显式报错行。
- **`R4 #2` 赛前只读验箱**（`LIVE_Q_IMU`，6/6 `top_rect`）：确认 `30 cm` 面朝向机器人，`pos_b=(+0.926, +0.083, -0.740) m`，`yaw=+3.7°~+5.4°`（`c2≈+4°`），`conf=0.86~0.90`，`pts=984~1014`，`col=1.00`。

| 指标 | `R4 #1` `session_20261228-200955`（`90°` 横摆误测） | `R4 #2` `session_20261228-203911`（`0°` 正摆实测） |
| :--- | :--- | :--- |
| 步数 / 总时长 / 退出原因 | `6899`（`137.96 s`）/ `operator_o_key` | `3282`（`65.62 s`）/ `operator_o_key` |
| 状态轨迹 | `PRE(531)→GV(3133)→SEARCH(3008)→CARRY(226, 4.52 s)→DAMP(1)` | `PRE(313)→GV(4)→SEARCH(2518)→CARRY(446, 8.92 s)→DAMP(1)` |
| 全程 FSM / Loop `p50/p99/max` | `5.75/7.49/9.88` / `9.96/12.91/15.49 ms` | `5.81/7.52/8.50` / `10.11/12.83/13.86 ms` |
| **CARRY 段 Loop `p50/p99/max`（≥20 ms）** | **`10.94 / 13.68 / 15.49 ms`（`0` 步）** | **`10.60 / 13.19 / 13.86 ms`（`0` 步）** |
| **CARRY 段 `read/kin/fsm p99`** | `[1.51, 4.34, 8.59] ms` | `[1.49, 4.37, 7.99] ms` |
| `Async Vision`（ALL `p50/p99`） | `34.77 / 70.64 ms` | `38.97 / 151.84 ms`（深蹲峰值 **`369.0 ms`**） |
| `planner req / delivered` / `Age` / `TX WD` | `10 / 10` / `0.00/0.00 ms` / `0/0` | `21 / 19` / `0.00/0.00 ms` / `0/0` |
| `pelvis_z_m`（CARRY min/p50/max） | `0.511 / 0.749 / 0.761 m` | `0.410 / 0.696 / 0.760 m` |
| `palm_span_m`（CARRY min/p50/max） | `0.383 / 0.435 / 0.555 m` | `0.045 / 0.232 / 0.522 m`（合拢至空气拍手） |
| `contact_intent` / `BLIND_FK_LOCK` / `lift_stand_complete` | max `0.013` / `0` / `NONE (rise=0)` | max `1.000`（`>0.5`: `90` 步）/ `0` / `NONE (rise=0)` |
| `goal_dist_xy_m`（start / min / end） | `0.966 / 0.693 / 0.693 m` | `0.911 / 0.587 / 0.916 m` |
| `Ankle Jitter` / `max qd` / `max err` / `temp_max` | `0.019°` / `3.28 rad/s` / `0.745 rad` / `42.0 °C` | `0.024°` / `3.52 rad/s` / `1.419 rad` / `44.0 °C` |
| 现场现象 | `34 cm` 面朝机器人（实际 `90°` 横摆）且初距 `+1.21 m`；靠近后策略主动左转（`RhY cmd=+26°~+29°`，`nav_ang: -4.3°→-67.8°`）绕边，`t=4.18 s` 碰滑箱子 `+24.4 cm` 后怕摔按 `o` | `0°` 正摆直线走近至 `+0.46 m`（`nav_ang` 稳在 `-5°~+3°`）；深蹲合掌时**手位置太靠箱子近边缘而抓空**，防假举保护生效未进 `BLIND_FK_LOCK`，站回重看直至按 `o` |

### 24.5 实机 `R4` 抓空根因剖析与待主开发机修复清单（纯代码修复，无需重训权重）

- **`P0-4`（抓空直接元凶）：`FastLioUdpReceiver` 未扣除头部 Mid-360S 到 `torso_link` 的 `+0.41618 m` 杆臂**
  - **代码位置**：`scripts/sim2real/deploy_g1_onboard.py:1879-1883` 的 `FastLioUdpReceiver.drain()` 中 `self.mapper.is_calibrated` 始终为 `False`，直接把头部雷达世界坐标当作 `torso_link` 坐标（`URDF_MID360_POS_TORSO = [0.00028, 0.00003, 0.41618] m`，定义于 `kinematics_np.py:338`）。MuJoCo Sim2Sim 直接发布 `torso_link` 真值，故仿真不可见。
  - **实机 `203911` 铁证（箱子全程静止未动，误差与三角公式 `< 6 mm`）**：
    - `t=2.88 s`（未深蹲）：`goal_dist_xy = 0.925 m`；
    - `t=3.12 s`（`pz=0.527 m`, 前倾 `θ≈35°`）：`gd` 凭空骤降至 `0.707 m`（缩 `21.8 cm`，公式预测 `23.9 cm`）；
    - `t=4.10 s`（`pz=0.452 m`, 前倾 `θ≈53°`）：`gd` 凭空骤降至 **`0.587 m`**（缩 **`33.8 cm`**，公式预测 `0.41618 × sin(53°) = 33.2 cm`）；
    - `t=6.14~6.26 s`（空手站直，`θ→0°`）：`gd` 自行回弹至 **`0.916 m`**（与初始 `0.911 m` 仅差 `5 mm`）。
  - **物理后果**：深蹲期间 `t=3.34~4.00 s` 世界系反投影将错位的头部雷达坐标当躯干坐标，把箱子“拉近”约 `15 cm`（喂入 `obj.x=+0.472 m`、`ez` 漂高至 `0.265 m`，真实箱心在 `+0.627 m`），导致双掌伸至 `palm_mid.x=+0.54 m` 处合拢，正好短了 `10~15 cm` 抓在箱子近边缘滑脱（`span` 缩至 `0.049 m`）。
  - **修复方向**：在 `FastLioUdpReceiver.drain()`（或初始化世界系标定路径）中用 50 Hz 融合 `R_W_torso` 严格扣除雷达相对 `torso_link` 的杆臂偏移 `p_W_torso = p_W_mid - R_W_torso @ URDF_MID360_POS_TORSO`（并核查 `R_x(π)` 共轭后 `mid360_link` 偏移及 `LIVOX_MID360_EXT_T_IMU` 符号一致性；同时在 `deploy_g1_onboard.py` 为视觉时间戳配对 `T_W_torso_vision` 确认无混用）。
- **`P1-5`：深蹲近景 `vision_ms` 从 `38 ms` 飙升至 `138~369 ms`**
  - `203911` 中站立走近阶段子进程视觉为 `34~55 ms`，但 `t=2.88~4.56 s` 深蹲贴近目标时飙升至 `138.4 / 143.2 / 152.7 / 169.7 / 188.6 / 369.0 ms`（近景满屏有效深度点致点云处理耗时暴涨），直接放大了深蹲最关键 1 s 的视觉空窗与杆臂漂移。
  - **修复方向**：优化 `DepthBoxEstimator` 近景降采样/ROI 裁剪/早退上限，将深蹲近景 `vision_ms` 压回 `< 50 ms`。
- **`P1-6`：`GROUND_VERIFY` LIO 断流静默等待与 `livox` 无报错退出**
  - `203003/203132/203239` 期间 `livox` 进程退出导致 `UDP 28510` 断流（`livox.log` 末尾无显式报错），但 `GROUND_VERIFY` 仅静默卡住不进入 `SEARCH_AND_STAND`，操作员易误判为“按 Enter 后看不见箱子”。建议增加节流告警日志明确打印 `[WAIT] LIO offline (age=9999ms)`。
- **PC2 保留黑匣子路径**（供复现波形）：
  - `~/fusion-g1-runner/logs/sim2real/session_20261228-195855/run.npz`（`R3-A` 无视觉）
  - `~/fusion-g1-runner/logs/sim2real/session_20261228-200334/run.npz`（`R3-B` `orbbec` 子进程）
  - `~/fusion-g1-runner/logs/sim2real/session_20261228-200955/run.npz`（`R4 #1` `90°` 横摆碰箱）
  - `~/fusion-g1-runner/logs/sim2real/session_20261228-203911/run.npz`（`R4 #2` `0°` 正摆杆臂抓空）

### 24.6 实机未执行 / 待复测项（`PENDING_REAL`）

- `R1.3` 卷尺实测距离误差：`PENDING_REAL`
- `R4`（修复 `P0-4` / `P1-5` 后空场 `0°` 直行 `0.90 m` 完整抱起搬箱至 `SAFE_STAND`）：`PENDING_REAL`
- `R5`（`90°` 横向箱与斜向目标）：`PENDING_REAL`
- `R6`（持箱 `p` 锁臂暂停续搬与换位重捕）：`PENDING_REAL`
- `B1` ~ `B3`（Stage B 杂物避障）：`PENDING_REAL`

---

## 25. 面向实机 Section 24 `R4` 阻塞项（P0-4 / P1-5 / P1-6）的纯代码修复与回归（2026-12-28）

> 本次修复**纯代码完成、无需重训或微调权重**，沿用 `v3.5c` 延迟 DR 微调版 `tracker.onnx`（SHA-256 保持 `9683697b77140235e5374cae15fe08699797a6ce9d77e863ba612fb3e616f231` 不变），末端保持 Unitree G1 原厂橡胶手基线。

### 25.1 逐项根因修复清单

1. **`P0-4`（头部 Mid-360S `+0.41618 m` 杆臂扣除 + 地面 `z_W=0` 零点对齐 + 视觉时间戳严格配对）**（`scripts/sim2real/deploy_g1_onboard.py`、`docs/REAL_ROBOT_SIM2REAL_DEPLOY_GUIDE.md`）：
   - **杆臂扣除**：在 `FastLioUdpReceiver.drain()` 中，针对真机 68 字节 `GLIO` 数据（默认启用 `lever_arm_in_torso = URDF_MID360_POS_TORSO = [0.00028, 0.00003, 0.41618] m`，`R4 #2` 53° 深蹲实测吻合 `< 6 mm`；Sim2Sim 56 字节直传 `torso_link` 保持 `apply_lever_arm_on_56b=False` 不受影响），收到新 LIO 包时先做 `R_x(π)` 倒装共轭，再采用俯仰/横滚不变的 `R_err = T_base[:3,:3] @ R_torso_imu.T` 提取航向偏置得到 50 Hz 融合躯干姿态 `R_W_torso`，并严格执行 `p_W_torso = p_W_mid - R_W_torso @ URDF_MID360_POS_TORSO` 扣除头部杆臂后再做速度和外推（彻底消除深蹲期间假前冲速度与 `33.8 cm` 目标距离塌缩）。
   - **地面 `z_W = 0` 零点对齐**：当传入 50 Hz `torso_z_fk_m = -kin.z_floor_in_g_torso` 时，强制 `T_W_torso[2, 3] = torso_z_fk_m`，彻底解决真机 FAST-LIO2 头部零点（`z_W_lio=0`）与地面目标 `target_pos_w[2] = rest_center_z_m = 0.14 m`、`BoxPoseFusionFSM` `force_ground_z=True` 及 `DepthBoxEstimator` 之间的 `~79 cm` 垂向基准错位，同时消除深蹲期间 `est_obj_z_m` 上漂至 `0.265 m` 的伪影。
   - **视觉帧与躯干姿态严格时间配对**：将主控向隔离视觉子进程推送的 `"state"` 频率从 `15 Hz`（`65 ms` 节流）提升至 `~30 Hz`（`32 ms`，附带墙钟时间戳 `t_wall_s`），并在 `_vision_worker_proc` 内新增 `state_hist` 40 帧滑窗，按 `frame.timestamp_s` 对 `R_g_torso`、`z_floor_in_g_torso` 与 `T_W_torso` 执行 SLERP 线性插值配对 `kin_lite`（配合主循环 `PoseHistoryBuffer.lookup(frame_ts_s)`），避免深蹲快速俯仰时把当前躯干姿态与旧深度帧混配。
2. **`P1-5`（深蹲近景满屏深度图 `vision_ms` 13~23 倍加速）**（`scripts/sim2real/depth_box_perception.py`）：
   - **根因定位**：`848×480` 近景深蹲时箱体占满视野（`~15,000` 个工作区点），原 `cKDTree.sparse_distance_matrix` 在密集点云上产生 `100 万+` 条 COO 稀疏边（单帧吃掉 `107~200+ ms`），叠加 `_fit_known_box_xy` 的 `(90, 1740)` 百分位排序（`33 ms`）与 `_filter_self_arms_in_torso` 的 3D 广播临时张量（`21 ms`），共同在 Orin NX 上推高至 `138~369 ms`。
   - **优化方案**：
     1. 工作区预过滤合并为单次 `R_gt_opt` 矩阵乘，并在近景超密时采用向上取整步长上限 `<= 4000` 点（远距 `< 2000` 点完全不丢点）；
     2. `_filter_self_arms_in_torso` 改为逐球原地收缩活跃掩码（消除 `(N, K, 3)` 内存膨胀）；
     3. `_pick_best_cluster_3d` 与 `_extract_non_box_obstacles_b` 在 `cKDTree` 前引入 **3D/2D 体素网格去重聚合**（`2.0 cm / 3.5 cm` 体素质心聚类后通过 `vox_labels[inv_idx]` 映射回原始精确坐标），将近景图边数压降 200+ 倍（`107 ms → ~2 ms`）；
     4. `_fit_known_box_xy` 在旋转卡壳与 90° 搜索前保留边界点并上限采样至 `<= 320` 点，同时以纯 NumPy Andrew 单调链替换 2D `ConvexHull` 消除每次调用的 `qhull / mkstemp` 磁盘开销。
   - **本机 `848×480` 深蹲近景压测对比**：
     - `50°` 深蹲贴近箱体（`x=0.45 m`）：**`180.72 ms → 13.24 ms`**（`p95=15.22 ms`, `max=15.88 ms`，提速 **13.6×**，精度差异 `< 3 mm`）；
     - 满屏近景最坏情况（`0.55 m` 全屏有效深度）：**`286.81 ms → 12.21 ms`**（`p95=13.57 ms`, `max=14.34 ms`，提速 **23.5×**）。
3. **`P1-6`（`GROUND_VERIFY` LIO 断流节流告警）**（`scripts/sim2real/deploy_g1_onboard.py`）：
   - 在 `GROUND_VERIFY` 状态下当 `lio_age_ms > lio_timeout_ms` 且地面校验已通过或等待超过 `0.5 s` 时，每 `2.0 s` 节流打印 `[WAIT] LIO offline (age=...ms > ...ms, ground_ok=..., wait=...s); check livox/fastlio_udp_bridge on UDP 28510.`，彻底消除 `livox` 静默退出导致的“无提示卡死”误判。

### 25.2 本机严格零 PyTorch 回归验证结果

- **`P0-4` 60° 俯仰杆臂不变性专项验证**（68B `GLIO` + `inverted_roll_pi=True`，`yaw=+25°`，`pitch=0° → 60° → 0°` 全程扫描）：`p_W_torso` 最大漂移 **`0.0000 mm`**、`goal_dist_xy`（`0.90 m` 静止箱）最大漂移 **`0.0000 mm`**（远优于 `< 1 cm` 门禁）；零点 `z_mid=0` 下地面对齐 `T_W_torso[2, 3] = 0.7900 m` 精确无误。
- `tests/test_sim2real_deployment.py`：**9/9 PASS**（`30.38 s`，含新增 `TC-12` 第 24 项 60° 俯仰杆臂不变性与零点地面 Z 对齐、第 25 项 `848×480` 深蹲近景 `< 50 ms` 基准、第 26 项 `GROUND_VERIFY` LIO 断流告警与恢复）；`TC-08` 落点 `4.2 cm`，`TC-11` 双进程 `fsm_p99=5.65 ms / loop_p99=8.65 ms / ls_age_max=8.2 ms / wd=0`。
- `orin_check.py --mode all --ddim_steps 4`：**PASS**（`Py3.8 AST: checked=14 ok=True`，`tracker_p99=2.775 ms`、`generator_max=20.03 ms`、`loop_compute_p99=5.243 ms`，3 个 ONNX 均为 `opset=16 / trt85_safe=True`）。
- 本地 Stage A 空场双进程 `--manual_start` 完整搬箱回归：`PRE_HANGING → GROUND_VERIFY → SEARCH_AND_STAND [ARMED 3.0s] → CARRY_ACTIVE → SAFE_STAND [2.0s] → DAMPING_HOLD`（`operator_o_key`，零 `LocoClient.Damp()` / `SelectMode("ai")` 回退），`FSM p99=5.23 ms`、`Loop p99=7.51 ms`（`max=18.17 ms`，`0` 步 ≥20 ms）、`Async Vision p50/p99=8.14/15.04 ms`、`LowState Age p99=0.00 ms`、`TX WD=0/0`、`Min Carry Goal Dist=4.4 cm`。
- **实机待复测项（`PENDING_REAL`）**：PC2 拉取新提交重新打包后，直接复测 **`R4` 空场 `0°` 正摆直行 `0.90 m` 搬箱**（重点核对深蹲期 `goal_dist_xy_m` 稳定无 `33 cm` 塌缩、`est_obj_z_m` 稳定在 `~0.14 m`、近景 `vision_ms < 50 ms` 及完整起箱→搬运→落箱 `SAFE_STAND`），通过后按规范推进 `R5` / `R6` 与 Stage B。
