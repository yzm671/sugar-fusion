# SUGAR v3.5b Unitree G1 EDU — 远程 Sim2Sim 与部署测试结果回报单

> **使用说明**：远程测试主机按 [SIM2SIM_AND_DEPLOY_HANDOFF.md](./SIM2SIM_AND_DEPLOY_HANDOFF.md) 完成验证后，请将实测数据直接填入本文件对应表格（可使用 `python scripts/sim2real/analyze_run_npz.py <run.npz> --sim_truth <truth.json>` 一键生成 Markdown），然后提交并推送回分支 `v2-speed-opt`。

---

## 0. 主开发机（Windows）离线基线参考（已完成）

- **测试日期**：2026-12-26（commit 基准：`v2-speed-opt`）
- **环境**：Windows 11 / Python 3.11 / `mujoco 4.2.0` / `onnxruntime 1.30.0 (CPU)` / 无 `unitree_sdk2py`
- **已完成离线验证**：
  - 实机退化压测 (`stress_test_sim2real.py`)：**6/6 (100%) PASS**（`24ms + 80/120ms` 延迟、轻箱 `0.40kg`、低摩擦软橡胶手、35cm 高箱 OOD、实体杂物 0 碰撞）
  - Opset-16 ONNX 数值对齐：`tracker` `1.74e-06`、`obs_encoder` `1.19e-06`、`denoiser` `2.15e-06`、4 步 DDIM 轨迹 `3.25e-06`（全图 `trt85_safe=True`, `forbidden=[]`）
  - `orin_check.py --ddim_steps 4`（CPU）：`tracker p99=1.68 ms`、`generator max=19.89 ms`、`astar p50=0.95 ms`、`loop_compute p99=4.37 ms`
  - `test_sim2real_deployment.py`：`TC-01 ~ TC-11` 全通（含零 PyTorch ONNX 闭环 `final_err=5.7 cm`、SHM + 支架倾角标定残差 `0.002°`、双进程 UDP+SHM 联调）

---

## 1. 远程测试主机环境信息（待填写）

| 字段 | 填写内容 |
| :--- | :--- |
| 测试日期 / 操作人 | `TODO` |
| 主机类型（开发机 Linux / Jetson Orin NX PC2） | `TODO` |
| 操作系统与内核 | `TODO` |
| Python 版本与虚拟环境路径 | `TODO` |
| `unitree_sdk2py` / `cyclonedds` 版本 | `TODO` |
| `mujoco` / `onnxruntime` / `TensorRT` 版本 | `TODO` |
| 是否放置了真实 G1 STL 网格 (`descriptions/`) | `是 / 否` |
| 测试拉取的 Git Commit Hash (`git rev-parse --short HEAD`) | `TODO` |

---

## 2. 阶段 1：离线自检与 TensorRT 8.5.2 FP16 实测（待填写）

| 检查项 | 状态 (`PASS/FAIL/SKIP`) | 关键指标 / 耗时 | 备注 / 报错摘要 |
| :--- | :---: | :--- | :--- |
| `tests/test_sim2real_deployment.py` (`TC-01~TC-11`) | `TODO` | `TODO` | `TODO` |
| `orin_check.py --mode all --ddim_steps 4` | `TODO` | `tracker p99=__ms / gen max=__ms / loop p99=__ms` | `TODO` |
| `trtexec` 编译 `tracker.onnx` (FP16) | `TODO` | `median=__ms / p99=__ms` | `TODO` |
| `trtexec` 编译 `generator_obs_encoder.onnx` (FP16) | `TODO` | `median=__ms / p99=__ms` | `TODO` |
| `trtexec` 编译 `generator_denoiser.onnx` (FP16) | `TODO` | `median=__ms / p99=__ms` | `TODO` |

---

## 3. 阶段 2：双进程 SDK2 CycloneDDS 虚拟真机 Sim2Sim 结果（待填写）

> 使用传输方式：`[ ] unitree_sdk2py CycloneDDS (domain=1, lo)` / `[ ] UDP Loopback`

| 用例 | 场景描述 | 状态 (`PASS/FAIL`) | 最低骨盆高度 `min_pz` | 落点误差 / C2 朝向误差 | 杂物碰撞 `clutter_hits` | 主循环 `p99` / 踝抖动 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **S1** | 空场直行 (`straight`, `move_xy=0.90 0`) | `TODO` | `__ m` | `__ cm / __°` | `0` | `__ ms / __°` | `TODO` |
| **S2** | 支架倾角 `(+1.30,+5.52)` 按 `c` 标定 + `rot90` | `TODO` | `__ m` | `__ cm / __°` | `0` | `__ ms / __°` | 标定残差: `__° / __mm` |
| **S3** | 轻箱 `0.40kg` + 持箱按 `p` 暂停 3s 后按 `p` 续搬 | `TODO` | `__ m` | `__ cm / __°` | `0` | `__ ms / __°` | 暂停期间是否掉箱: `__` |
| **S4** | Stage B 杂物避障 (`rot90 --clutter --enable_avoidance`) | `TODO` | `__ m` | `__ cm / __°` | `__` | `__ ms / __°` | 确认障碍数: `__` |
| **S5** | 急停 `o` 键 / 看门狗 `120ms` 断连退回 `kd=8.0` | `TODO` | — | — | — | — | `TODO` |

### 3.1 `analyze_run_npz.py` 原始诊断输出粘贴区

```markdown
<!-- 请将各用例 `python scripts/sim2real/analyze_run_npz.py ...` 输出的 Markdown 粘贴于此 -->
```

---

## 4. 阶段 3：物理 Unitree G1 EDU PC2 实机验证记录（如有实机时填写，否则保持 `PENDING_REAL`）

| 验收项 | 阶段 | 状态 (`PASS/FAIL/PENDING_REAL`) | 实测现象与关键数值 | `run.npz` 文件名 |
| :--- | :---: | :---: | :--- | :--- |
| **R1** 悬空软启动 + `o` / `L2+B` 阻尼退出 | Stage A | `PENDING_REAL` | | |
| **R2** 落地闭环站立 + 按 `c` 标定 `gemini335_calib.yaml` | Stage A | `PENDING_REAL` | | |
| **R3** 原地近距抓放（实箱尺寸/高度/被动橡胶手夹持检验） | Stage A | `PENDING_REAL` | 实箱尺寸: `__×__×__cm`, 重 `__kg` | |
| **R4** 空场直行搬运 (`--move_xy 0.90 0`) | Stage A | `PENDING_REAL` | | |
| **R5** 旋转箱 / 侧向箱搬运 (`45° / 90°`) | Stage A | `PENDING_REAL` | | |
| **R6** 接近途中挪箱重锚 + 遮挡重获取 + 持箱 `p` 暂停 | Stage A | `PENDING_REAL` | | |
| **B1** 单障碍物侧向避障 (`session-clutter`) | Stage B | `PENDING_REAL` | | |
| **B2** 路径阻挡绕行搬运 | Stage B | `PENDING_REAL` | | |
| **B3** 多杂物连续多轮搬运 | Stage B | `PENDING_REAL` | | |

---

## 5. 异常现象、日志片段与希望调整的问题清单（重点填写）

> 请列出测试中观察到的任何问题（如：CycloneDDS 连接/QoS 报错、SHM 丢帧、特定角度摔倒、放箱朝向偏差、橡胶手打滑、避障绕路不自然、帧率波动等），以便主开发机直接定位修改：

1. **问题 1**：`TODO`
   - 复现命令与参数：
   - 现象描述 / 终端报错日志：
   - 对应 `run.npz` / `sim_truth.json` 关键数据：

2. **问题 2**：`TODO`
