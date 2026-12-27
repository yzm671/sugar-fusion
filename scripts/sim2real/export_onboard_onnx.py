"""TRT 8.5.2-Safe (`opset <= 16`, Zero `LayerNormalization`) ONNX Exporter & Equivalence Verifier.

Exports our `v3.5` Tracker + `v3.5b` 54-D C2-Ori Diffusion Generator into 3 standalone ONNX graphs + JSON metadata
ready for Jetson Orin NX 16GB (`Python 3.8.10`, TensorRT `8.5.2.2` FP16 + ONNXRuntime CPU):

  1. `tracker.onnx` + `tracker_meta.json`
     - Input : `obs_510` (1, 510) float32
     - Output: `action_29` (1, 29) float32 (policy joint order, with `empty_obj_mask`, `c2_canonicalize_obj`,
       `goal_rms`, `state_rms`, `MotionEncoder`, `Decoder`, and `use_ref_residual` fused inside the graph)
  2. `generator_obs_encoder.onnx`
     - Inputs: `obj_pos_b` (1, 1, 3), `obj_ori_b` (1, 1, 6), `last_action` (1, 1, 36),
               `target_obj_pos_b` (1, 1, 3), `target_obj_ori_b` (1, 1, 6)
     - Output: `obs_tokens` (1, 4, 256) float32 (with `LinearNormalizer`, multi-scale `goal_delta` + C2 yaw delta,
       and decomposed `LayerNorm` fused inside the graph)
  3. `generator_denoiser.onnx` + `generator_meta.json`
     - Inputs: `sample` (1, 8, 36) float32, `timestep` (1,) int64, `cond` (1, 4, 256) float32,
               `attn_bias` (1, 1, 1, 5) float32 (`0.0` keep, `-1e4` drop `last_action` token)
     - Output: `model_output` (1, 8, 36) float32

Enforces `INV-01` (Python 3.8 AST compatible) and `INV-11 / LEGACY-01` (opset 16, explicit `LayerNorm` / `RmsNorm`
decomposition, `fused_attn=False`, zero `LayerNormalization` or `nan_to_num` ops).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
_SUGAR_IL_SRC = _FUSION_ROOT / "source" / "sugar_il"
for _p in (_FUSION_ROOT, _SUGAR_RL_SRC, _SUGAR_IL_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _install_export_safe_modules(root_module: Any) -> int:
    """Recursively replace `nn.LayerNorm`, `RunningMeanStd`, `RmsNorm`, `Attention`, `CrossAttention` for opset 16."""
    import torch
    import torch.nn as nn
    from timm.models.vision_transformer import Attention as TimmAttention
    from timm.models.vision_transformer import RmsNorm as TimmRmsNorm
    from sugar_il.model.diffusion.transformer_for_action_diffusion import CrossAttention
    from sugar_rl.supermimic.networks import RunningMeanStd

    class _DecomposedLayerNorm(nn.Module):
        """Opset-16 / TensorRT 8.5.2 safe LayerNorm (emits zero `LayerNormalization` ops)."""

        def __init__(self, orig: nn.LayerNorm) -> None:
            super().__init__()
            self.eps = float(orig.eps)
            if orig.weight is not None:
                self.weight = nn.Parameter(orig.weight.detach().clone())
            else:
                self.register_parameter("weight", None)
            if orig.bias is not None:
                self.bias = nn.Parameter(orig.bias.detach().clone())
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mean = x.mean(dim=-1, keepdim=True)
            diff = x - mean
            var = (diff * diff).mean(dim=-1, keepdim=True)
            y = diff * torch.rsqrt(var + self.eps)
            if self.weight is not None:
                y = y * self.weight
            if self.bias is not None:
                y = y + self.bias
            return y

    class _DecomposedRmsNorm(nn.Module):
        """Opset-16 / TensorRT 8.5.2 safe RmsNorm."""

        def __init__(self, orig: TimmRmsNorm) -> None:
            super().__init__()
            self.eps = float(orig.eps)
            self.weight = nn.Parameter(orig.weight.detach().clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
            return y * self.weight

    class _ExportRunningMeanStd(nn.Module):
        """Opset-16 safe RunningMeanStd without `aten::nan_to_num`."""

        def __init__(self, orig: RunningMeanStd) -> None:
            super().__init__()
            self.clip = float(orig.clip)
            self.register_buffer("mean", orig.mean.detach().clone().float())
            inv_std = 1.0 / torch.sqrt(orig.var.detach().clone().float() + float(orig.eps))
            self.register_buffer("inv_std", inv_std)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return ((x - self.mean) * self.inv_std).clamp(-self.clip, self.clip)

    class _ExportCrossAttention(nn.Module):
        """TRT 8.5.2 FP16-safe CrossAttention accepting additive float32 `attn_bias` `(B, 1, 1, L)`."""

        def __init__(self, orig: CrossAttention) -> None:
            super().__init__()
            self.num_heads = int(orig.num_heads)
            self.head_dim = int(orig.head_dim)
            self.scale = float(orig.scale)
            self.q = copy.deepcopy(orig.q)
            self.kv = copy.deepcopy(orig.kv)
            self.q_norm = copy.deepcopy(orig.q_norm)
            self.k_norm = copy.deepcopy(orig.k_norm)
            self.proj = copy.deepcopy(orig.proj)

        def forward(
            self,
            x: torch.Tensor,
            c: torch.Tensor,
            training: bool = False,
            gen_attn_map: bool = False,
            attn_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            B, N, C = x.shape
            L = c.shape[1]
            q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            kv = self.kv(c).reshape(B, L, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            k, v = kv[0], kv[1]
            q = self.q_norm(q)
            k = self.k_norm(k)
            attn = torch.matmul(q * self.scale, k.transpose(-2, -1))
            if attn_mask is not None:
                attn = attn + attn_mask
            attn = torch.softmax(attn, dim=-1)
            out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(B, N, C)
            return self.proj(out), None

    replaced = 0

    def _recurse(mod: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.LayerNorm):
                setattr(mod, name, _DecomposedLayerNorm(child))
                replaced += 1
            elif isinstance(child, TimmRmsNorm):
                setattr(mod, name, _DecomposedRmsNorm(child))
                replaced += 1
            elif isinstance(child, RunningMeanStd):
                setattr(mod, name, _ExportRunningMeanStd(child))
                replaced += 1
            elif isinstance(child, CrossAttention):
                new_ca = _ExportCrossAttention(child)
                _recurse(new_ca)
                setattr(mod, name, new_ca)
                replaced += 1
            else:
                if isinstance(child, TimmAttention):
                    child.fused_attn = False
                _recurse(child)

    _recurse(root_module)
    return replaced


def audit_onnx_opset_and_ops(onnx_path: Path) -> Dict[str, Any]:
    """Audit exported ONNX graph for opset <= 16 and zero forbidden TRT 8.5.2 ops."""
    raw = onnx_path.read_bytes()
    forbidden_set = {"LayerNormalization", "ScaledDotProductAttention", "IsNaN", "GroupNormalization"}
    op_types: List[str] = []
    opset_version: Optional[int] = None
    try:
        import onnx

        model = onnx.load(str(onnx_path))
        onnx.checker.check_model(model)
        opset_version = int(model.opset_import[0].version) if model.opset_import else None
        op_types = sorted({str(n.op_type) for n in model.graph.node})
        found_forbidden = sorted([op for op in op_types if op in forbidden_set])
    except ImportError:
        found_forbidden = []
        for tok_s in sorted(forbidden_set):
            tok = tok_s.encode("ascii")
            sig = bytes([0x22, len(tok)]) + tok
            if sig in raw:
                found_forbidden.append(tok_s)
    return {
        "path": str(onnx_path),
        "size_bytes": len(raw),
        "opset_version": opset_version,
        "op_types": op_types,
        "forbidden_ops": found_forbidden,
        "trt85_safe": (len(found_forbidden) == 0) and (opset_version is None or opset_version <= 16),
    }


def _ddim_step_np(
    model_output: np.ndarray,
    timestep: int,
    prev_timestep: int,
    sample: np.ndarray,
    alphas_cumprod: np.ndarray,
    *,
    prediction_type: str = "epsilon",
    clip_sample: bool = True,
    set_alpha_to_one: bool = True,
) -> np.ndarray:
    """Exact pure-NumPy replica of `diffusers.DDIMScheduler.step` (`eta=0.0`, zero PyTorch/diffusers dependency)."""
    alpha_prod_t = float(alphas_cumprod[int(timestep)])
    if prev_timestep >= 0:
        alpha_prod_t_prev = float(alphas_cumprod[int(prev_timestep)])
    else:
        alpha_prod_t_prev = 1.0 if set_alpha_to_one else float(alphas_cumprod[0])
    beta_prod_t = 1.0 - alpha_prod_t

    if prediction_type == "epsilon":
        pred_original = (sample - math.sqrt(beta_prod_t) * model_output) / math.sqrt(alpha_prod_t)
        pred_epsilon = model_output
    elif prediction_type == "sample":
        pred_original = model_output
        pred_epsilon = (sample - math.sqrt(alpha_prod_t) * pred_original) / math.sqrt(beta_prod_t)
    elif prediction_type == "v_prediction":
        pred_original = math.sqrt(alpha_prod_t) * sample - math.sqrt(beta_prod_t) * model_output
        pred_epsilon = math.sqrt(alpha_prod_t) * model_output + math.sqrt(beta_prod_t) * sample
    else:
        raise ValueError("Unsupported prediction_type: %s" % prediction_type)

    if clip_sample:
        pred_original = np.clip(pred_original, -1.0, 1.0)
    pred_sample_dir = math.sqrt(max(0.0, 1.0 - alpha_prod_t_prev)) * pred_epsilon
    return math.sqrt(alpha_prod_t_prev) * pred_original + pred_sample_dir


def _ddim_timesteps_np(
    num_train_timesteps: int,
    num_inference_steps: int,
    *,
    timestep_spacing: str = "leading",
    steps_offset: int = 0,
) -> np.ndarray:
    """Exact replica of `diffusers.DDIMScheduler.set_timesteps`."""
    if timestep_spacing == "linspace":
        ts = np.linspace(0, num_train_timesteps - 1, num_inference_steps).round()[::-1].copy().astype(np.int64)
    elif timestep_spacing == "leading":
        step_ratio = num_train_timesteps // num_inference_steps
        ts = (np.arange(0, num_inference_steps) * step_ratio).round()[::-1].copy().astype(np.int64)
        ts += int(steps_offset)
    elif timestep_spacing == "trailing":
        step_ratio = num_train_timesteps / float(num_inference_steps)
        ts = np.round(np.arange(num_train_timesteps, 0, -step_ratio)).astype(np.int64) - 1
    else:
        raise ValueError("Unsupported timestep_spacing: %s" % timestep_spacing)
    return ts


def export_tracker_onnx(
    tracker_ckpt: Path,
    out_dir: Path,
    *,
    opset: int = 16,
) -> Dict[str, Any]:
    """Export `tracker.onnx` + `tracker_meta.json` and verify against PyTorch via ONNXRuntime."""
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from scripts.sim2real.kinematics_np import G1_29DOF_SDK_JOINT_NAMES, compute_isaaclab_bfs_joint_names
    from sugar_rl.supermimic.trainer import load_supermimic_policy
    from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = torch.load(str(tracker_ckpt), map_location="cpu", weights_only=False)
    policy_ref = load_supermimic_policy(tracker_ckpt, device="cpu")
    policy_ref.eval()

    policy_exp = copy.deepcopy(policy_ref)
    policy_exp.eval()
    n_rep = _install_export_safe_modules(policy_exp)

    class _TrackerExportWrapper(nn.Module):
        def __init__(self, pol: nn.Module) -> None:
            super().__init__()
            self.pol = pol

        def forward(self, obs_510: torch.Tensor) -> torch.Tensor:
            return self.pol.act_inference(obs_510)

    wrapper = _TrackerExportWrapper(policy_exp)
    wrapper.eval()

    onnx_path = out_dir / "tracker.onnx"
    dummy_obs = torch.zeros((1, 510), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_obs,),
            str(onnx_path),
            input_names=["obs_510"],
            output_names=["action_29"],
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )

    audit = audit_onnx_opset_and_ops(onnx_path)
    if not audit["trt85_safe"]:
        raise RuntimeError("Forbidden TRT 8.5.2 ops found in tracker.onnx: %s" % audit["forbidden_ops"])

    # Numerical equivalence check across 5 diverse probes (both contact=0 and contact=1, near & far obj)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(2026)
    max_abs_err = 0.0
    for i in range(5):
        obs_np = rng.normal(0.0, 0.35, size=(1, 510)).astype(np.float32)
        obs_np[0, 35] = 0.0 if (i % 2 == 0) else 1.0
        obs_np[0, 501:504] = np.array([0.45 if i < 2 else 1.25, 0.12 * (i - 2), -0.55], dtype=np.float32)
        with torch.no_grad():
            ref_out = policy_ref.act_inference(torch.from_numpy(obs_np)).numpy()
        ort_out = sess.run(["action_29"], {"obs_510": obs_np})[0]
        max_abs_err = max(max_abs_err, float(np.max(np.abs(ref_out - ort_out))))

    if max_abs_err >= 1e-4:
        raise RuntimeError("tracker.onnx equivalence failed: max_abs_err=%.6e >= 1e-4" % max_abs_err)

    # Extract exact joint orders and PD actuator parameters
    pol_joint_names = list(payload.get("joint_names", G1_29DOF_SDK_JOINT_NAMES))
    bfs_joint_names = compute_isaaclab_bfs_joint_names()
    sdk_joint_names = list(G1_29DOF_SDK_JOINT_NAMES)
    bfs_to_pol = [bfs_joint_names.index(n) for n in pol_joint_names]
    pol_to_bfs = [pol_joint_names.index(n) for n in bfs_joint_names]
    sdk_to_pol = [sdk_joint_names.index(n) for n in pol_joint_names]
    pol_to_sdk = [pol_joint_names.index(n) for n in sdk_joint_names]

    act_params = build_g1_actuator_params(sdk_joint_names)
    kp_sdk = [float(act_params.stiffness[i]) for i in range(29)]
    kd_sdk = [float(act_params.damping[i]) for i in range(29)]
    torque_limit_sdk = [float(act_params.effort_limit[i]) for i in range(29)]

    meta = {
        "format": "sugar_v35_tracker_onnx_v1",
        "opset": int(opset),
        "obs_dim": 510,
        "action_dim": 29,
        "history_len": 5,
        "empty_obj_mask": bool(getattr(policy_ref, "empty_obj_mask", False)),
        "c2_canonicalize_obj": bool(getattr(policy_ref, "c2_canonicalize_obj", False)),
        "use_ref_residual": bool(getattr(policy_ref, "use_ref_residual", False)),
        "pol_joint_names": pol_joint_names,
        "bfs_joint_names": bfs_joint_names,
        "sdk_joint_names": sdk_joint_names,
        "bfs_to_pol": bfs_to_pol,
        "pol_to_bfs": pol_to_bfs,
        "sdk_to_pol": sdk_to_pol,
        "pol_to_sdk": pol_to_sdk,
        "default_joint_pos_pol": [float(v) for v in policy_ref.default_joint_pos.detach().cpu().numpy()],
        "action_scale_pol": [float(v) for v in policy_ref.action_scale.detach().cpu().numpy()],
        "kp_sdk": kp_sdk,
        "kd_sdk": kd_sdk,
        "torque_limit_sdk": torque_limit_sdk,
        "replaced_modules": int(n_rep),
        "max_abs_err": float(max_abs_err),
    }
    meta_path = out_dir / "tracker_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "onnx_path": str(onnx_path),
        "meta_path": str(meta_path),
        "max_abs_err": max_abs_err,
        "audit": audit,
    }


def export_generator_onnx(
    generator_ckpt: Path,
    out_dir: Path,
    *,
    opset: int = 16,
    default_ddim_steps: int = 4,
) -> Dict[str, Any]:
    """Export `generator_obs_encoder.onnx` + `generator_denoiser.onnx` + `generator_meta.json` and verify DDIM."""
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from sugar_il.wrapper.sugar_il_wrapper import DOWNSAMPLE_RATE, GeneratorWrapper

    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper_ref = GeneratorWrapper.load(str(generator_ckpt), device="cpu")
    pol_ref = wrapper_ref.policy
    pol_ref.eval()

    pol_exp = copy.deepcopy(pol_ref)
    pol_exp.eval()
    n_rep = _install_export_safe_modules(pol_exp)

    if wrapper_ref.use_proprio or (not wrapper_ref.use_last_action) or (not wrapper_ref.use_target):
        raise RuntimeError(
            "Exporter targets v3.5b config (`use_last_action=True, use_target=True, use_proprio=False`)."
        )

    use_target_ori = bool(wrapper_ref.use_target_ori)
    n_obs_steps = int(wrapper_ref.n_obs_steps)
    horizon = int(wrapper_ref.horizon)
    action_dim = int(wrapper_ref.action_dim)

    class _ObsEncoderExportWrapper(nn.Module):
        def __init__(self, pol: Any) -> None:
            super().__init__()
            self.pol = pol

        def forward(
            self,
            obj_pos_b: torch.Tensor,
            obj_ori_b: torch.Tensor,
            last_action: torch.Tensor,
            target_obj_pos_b: torch.Tensor,
            target_obj_ori_b: torch.Tensor,
        ) -> torch.Tensor:
            raw_obs = {
                "obj_pos_b": obj_pos_b,
                "obj_ori_b": obj_ori_b,
                "last_action": last_action,
                "target_obj_pos_b": target_obj_pos_b,
                "target_obj_ori_b": target_obj_ori_b,
            }
            nobs = self.pol.normalizer.normalize(raw_obs)
            nobs = self.pol._append_goal_delta(raw_obs, nobs)
            return self.pol.obs_encoder(nobs, training=False)

    class _DenoiserExportWrapper(nn.Module):
        def __init__(self, dit_model: nn.Module) -> None:
            super().__init__()
            self.dit = dit_model

        def forward(
            self,
            sample: torch.Tensor,
            timestep: torch.Tensor,
            cond: torch.Tensor,
            attn_bias: torch.Tensor,
        ) -> torch.Tensor:
            out, _ = self.dit(sample, timestep, cond, training=False, gen_attn_map=False, attn_mask=attn_bias)
            return out

    enc_wrapper = _ObsEncoderExportWrapper(pol_exp)
    enc_wrapper.eval()
    den_wrapper = _DenoiserExportWrapper(pol_exp.model)
    den_wrapper.eval()

    dummy_obj_p = torch.zeros((1, n_obs_steps, 3), dtype=torch.float32)
    dummy_obj_o = torch.tensor([[[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]], dtype=torch.float32).repeat(1, n_obs_steps, 1)
    dummy_last = torch.zeros((1, n_obs_steps, action_dim), dtype=torch.float32)
    dummy_tgt_p = torch.zeros((1, n_obs_steps, 3), dtype=torch.float32)
    dummy_tgt_o = dummy_obj_o.clone()

    enc_path = out_dir / "generator_obs_encoder.onnx"
    with torch.no_grad():
        dummy_cond = enc_wrapper(dummy_obj_p, dummy_obj_o, dummy_last, dummy_tgt_p, dummy_tgt_o)
        torch.onnx.export(
            enc_wrapper,
            (dummy_obj_p, dummy_obj_o, dummy_last, dummy_tgt_p, dummy_tgt_o),
            str(enc_path),
            input_names=["obj_pos_b", "obj_ori_b", "last_action", "target_obj_pos_b", "target_obj_ori_b"],
            output_names=["obs_tokens"],
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )

    n_cond_tokens = int(dummy_cond.shape[1])
    emb_dim = int(dummy_cond.shape[2])
    dummy_sample = torch.zeros((1, horizon, action_dim), dtype=torch.float32)
    dummy_t = torch.tensor([50], dtype=torch.int64)
    dummy_bias = torch.zeros((1, 1, 1, n_cond_tokens + 1), dtype=torch.float32)

    den_path = out_dir / "generator_denoiser.onnx"
    with torch.no_grad():
        torch.onnx.export(
            den_wrapper,
            (dummy_sample, dummy_t, dummy_cond, dummy_bias),
            str(den_path),
            input_names=["sample", "timestep", "cond", "attn_bias"],
            output_names=["model_output"],
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )

    enc_audit = audit_onnx_opset_and_ops(enc_path)
    den_audit = audit_onnx_opset_and_ops(den_path)
    if not enc_audit["trt85_safe"]:
        raise RuntimeError("Forbidden TRT 8.5.2 ops in generator_obs_encoder.onnx: %s" % enc_audit["forbidden_ops"])
    if not den_audit["trt85_safe"]:
        raise RuntimeError("Forbidden TRT 8.5.2 ops in generator_denoiser.onnx: %s" % den_audit["forbidden_ops"])

    # Extract scheduler + action normalizer metadata
    sched = pol_ref.noise_scheduler
    alphas_cumprod = sched.alphas_cumprod.detach().cpu().numpy().astype(np.float64)
    act_params = pol_ref.normalizer.params_dict["action"]
    act_scale = act_params["scale"].detach().cpu().numpy().astype(np.float32)
    act_offset = act_params["offset"].detach().cpu().numpy().astype(np.float32)
    obs_part_len = list(getattr(pol_ref.model, "obs_part_length", [1, 1, 1, 1]))

    # Verify numerical equivalence across 3 probes (both keep & drop_last_action, full 4-step DDIM trajectory!)
    enc_sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    den_sess = ort.InferenceSession(str(den_path), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(777)
    max_enc_err = 0.0
    max_den_err = 0.0
    max_traj_err = 0.0

    for probe_idx in range(3):
        drop_la = probe_idx == 2
        op = rng.uniform(-1.2, 1.5, size=(1, n_obs_steps, 3)).astype(np.float32)
        oo = np.array([[[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]], dtype=np.float32)
        th = float(rng.uniform(-0.8, 0.8))
        c, s = math.cos(th), math.sin(th)
        oo[0, 0] = np.array([c, -s, s, c, 0.0, 0.0], dtype=np.float32)
        tp = rng.uniform(-1.0, 2.0, size=(1, n_obs_steps, 3)).astype(np.float32)
        to = oo.copy()
        la = rng.normal(0.0, 0.25, size=(1, n_obs_steps, action_dim)).astype(np.float32)

        raw_obs_t = {
            "obj_pos_b": torch.from_numpy(op),
            "obj_ori_b": torch.from_numpy(oo),
            "last_action": torch.from_numpy(la),
            "target_obj_pos_b": torch.from_numpy(tp),
            "target_obj_ori_b": torch.from_numpy(to),
        }
        with torch.no_grad():
            nobs_t = pol_ref.normalizer.normalize(raw_obs_t)
            nobs_t = pol_ref._append_goal_delta(raw_obs_t, nobs_t)
            cond_ref = pol_ref.obs_encoder(nobs_t, training=False).numpy()

        cond_ort = enc_sess.run(
            ["obs_tokens"],
            {
                "obj_pos_b": op,
                "obj_ori_b": oo,
                "last_action": la,
                "target_obj_pos_b": tp,
                "target_obj_ori_b": to,
            },
        )[0]
        max_enc_err = max(max_enc_err, float(np.max(np.abs(cond_ref - cond_ort))))

        # Full 4-step deterministic DDIM rollout with identical initial noise z0
        z0 = rng.normal(0.0, 1.0, size=(1, horizon, action_dim)).astype(np.float32)
        pol_ref.num_inference_steps = int(default_ddim_steps)
        sched.set_timesteps(int(default_ddim_steps))
        ts_np = _ddim_timesteps_np(
            int(sched.config.num_train_timesteps),
            int(default_ddim_steps),
            timestep_spacing=str(sched.config.timestep_spacing),
            steps_offset=int(sched.config.steps_offset),
        )
        assert np.array_equal(ts_np, sched.timesteps.cpu().numpy().astype(np.int64))

        attn_mask_t = None
        attn_bias_np = np.zeros((1, 1, 1, n_cond_tokens + 1), dtype=np.float32)
        if drop_la:
            r0 = int(obs_part_len[0])
            r1 = r0 + int(obs_part_len[1])
            attn_mask_t = torch.ones((1, 1, 1, n_cond_tokens + 1), dtype=torch.bool)
            attn_mask_t[:, :, :, r0:r1] = False
            attn_bias_np[:, :, :, r0:r1] = -1.0e4

        traj_t = torch.from_numpy(z0.copy())
        traj_np = z0.copy()
        step_ratio = int(sched.config.num_train_timesteps) // int(default_ddim_steps)
        for step_i, t_val in enumerate(ts_np):
            with torch.no_grad():
                mo_t, _ = pol_ref.model(
                    traj_t,
                    torch.tensor([int(t_val)], dtype=torch.long),
                    torch.from_numpy(cond_ref),
                    training=False,
                    gen_attn_map=False,
                    attn_mask=attn_mask_t,
                )
                traj_t = sched.step(mo_t, int(t_val), traj_t).prev_sample
            mo_np = den_sess.run(
                ["model_output"],
                {
                    "sample": traj_np,
                    "timestep": np.array([int(t_val)], dtype=np.int64),
                    "cond": cond_ort,
                    "attn_bias": attn_bias_np,
                },
            )[0]
            if step_i == 0:
                max_den_err = max(max_den_err, float(np.max(np.abs(mo_t.numpy() - mo_np))))
            prev_t = int(t_val) - step_ratio
            traj_np = _ddim_step_np(
                mo_np,
                int(t_val),
                prev_t,
                traj_np,
                alphas_cumprod,
                prediction_type=str(sched.config.prediction_type),
                clip_sample=bool(sched.config.clip_sample),
                set_alpha_to_one=bool(sched.config.set_alpha_to_one),
            ).astype(np.float32)

        with torch.no_grad():
            act_ref = pol_ref.normalizer["action"].unnormalize(traj_t).numpy()
        act_ort = (traj_np - act_offset[None, None, :]) / act_scale[None, None, :]
        max_traj_err = max(max_traj_err, float(np.max(np.abs(act_ref - act_ort))))

    if max_traj_err >= 0.01:
        raise RuntimeError("Generator DDIM equivalence failed: max_traj_err=%.6e >= 0.01" % max_traj_err)

    meta = {
        "format": "sugar_v35b_generator_onnx_v1",
        "opset": int(opset),
        "n_obs_steps": n_obs_steps,
        "n_action_steps": int(wrapper_ref.n_action_steps),
        "horizon": horizon,
        "action_dim": action_dim,
        "downsample_rate": int(DOWNSAMPLE_RATE),
        "n_cond_tokens": n_cond_tokens,
        "emb_dim": emb_dim,
        "obs_part_length": [int(x) for x in obs_part_len],
        "use_target": bool(wrapper_ref.use_target),
        "use_target_ori": use_target_ori,
        "use_last_action": bool(wrapper_ref.use_last_action),
        "use_proprio": bool(wrapper_ref.use_proprio),
        "c2_canonicalize_obj": bool(wrapper_ref.c2_canonicalize_obj),
        "c2_canonicalize_target": bool(wrapper_ref.c2_canonicalize_target),
        "use_c2_ori_delta": bool(wrapper_ref.use_c2_ori_delta),
        "default_ddim_steps": int(default_ddim_steps),
        "scheduler": {
            "num_train_timesteps": int(sched.config.num_train_timesteps),
            "prediction_type": str(sched.config.prediction_type),
            "clip_sample": bool(sched.config.clip_sample),
            "set_alpha_to_one": bool(sched.config.set_alpha_to_one),
            "steps_offset": int(sched.config.steps_offset),
            "timestep_spacing": str(sched.config.timestep_spacing),
            "alphas_cumprod": [float(v) for v in alphas_cumprod],
        },
        "action_normalizer": {
            "scale": [float(v) for v in act_scale],
            "offset": [float(v) for v in act_offset],
        },
        "replaced_modules": int(n_rep),
        "max_enc_err": float(max_enc_err),
        "max_den_err": float(max_den_err),
        "max_traj_err": float(max_traj_err),
    }
    meta_path = out_dir / "generator_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "enc_path": str(enc_path),
        "den_path": str(den_path),
        "meta_path": str(meta_path),
        "max_enc_err": max_enc_err,
        "max_den_err": max_den_err,
        "max_traj_err": max_traj_err,
        "enc_audit": enc_audit,
        "den_audit": den_audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export v3.5 Tracker + v3.5b Generator to TRT 8.5.2-safe ONNX")
    ckpt_dir = _FUSION_ROOT / "outputs" / "CarryBox_sm_v3_5_omni" / "ckpts"
    parser.add_argument("--tracker_ckpt", type=str, default=str(ckpt_dir / "tracker.pt"))
    parser.add_argument("--generator_ckpt", type=str, default=str(ckpt_dir / "generator_54d_v3_5b_c2ori.ckpt"))
    parser.add_argument("--out_dir", type=str, default=str(_FUSION_ROOT / "sim2real" / "models" / "v35b_onnx"))
    parser.add_argument("--opset", type=int, default=16)
    parser.add_argument("--ddim_steps", type=int, default=4)
    parser.add_argument("--tracker_only", action="store_true", help="Export only tracker.onnx + tracker_meta.json (e.g. v3.5c delay-DR FT)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    print("=== Exporting v3.5 Tracker (opset %d) ===" % args.opset, flush=True)
    t_res = export_tracker_onnx(Path(args.tracker_ckpt), out_dir, opset=args.opset)
    print(
        "  [OK] tracker.onnx (%d bytes, trt85_safe=%s, max_abs_err=%.2e)"
        % (t_res["audit"]["size_bytes"], t_res["audit"]["trt85_safe"], t_res["max_abs_err"]),
        flush=True,
    )
    if args.tracker_only:
        print("TRACKER-ONLY ONNX EXPORT & EQUIVALENCE CHECK PASSED -> %s" % out_dir, flush=True)
        return

    print("=== Exporting v3.5b Generator (opset %d, DDIM=%d) ===" % (args.opset, args.ddim_steps), flush=True)
    g_res = export_generator_onnx(
        Path(args.generator_ckpt), out_dir, opset=args.opset, default_ddim_steps=args.ddim_steps
    )
    print(
        "  [OK] generator_obs_encoder.onnx (%d bytes, trt85_safe=%s, enc_err=%.2e)"
        % (g_res["enc_audit"]["size_bytes"], g_res["enc_audit"]["trt85_safe"], g_res["max_enc_err"]),
        flush=True,
    )
    print(
        "  [OK] generator_denoiser.onnx (%d bytes, trt85_safe=%s, den_err=%.2e, traj_err=%.2e)"
        % (
            g_res["den_audit"]["size_bytes"],
            g_res["den_audit"]["trt85_safe"],
            g_res["max_den_err"],
            g_res["max_traj_err"],
        ),
        flush=True,
    )
    print("ALL ONNX EXPORTS & EQUIVALENCE CHECKS PASSED -> %s" % out_dir, flush=True)


if __name__ == "__main__":
    main()
