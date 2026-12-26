"""Unit tests verifying all v3.5 Omnidirectional Generalization upgrades & v3.4b backward compatibility."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

_FUSION_ROOT = Path(__file__).resolve().parents[1]
for _p in (_FUSION_ROOT, _FUSION_ROOT / "source" / "sugar_rl", _FUSION_ROOT / "source" / "sugar_il"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from scripts.sugar_rl.augment_carrybox_steered import (
    build_all_660_v35_omni_pair_specs,
    synthesize_clip_pair_worker,
)
from scripts.sugar_rl.process_tracker_rollout import _canonicalize_rot6d_c2_np
from sugar_il.model.common.normalizer import LinearNormalizer
from sugar_il.model.encoder.generator_state_encoder import GeneratorStateObsEncoder
from sugar_il.policy.generator import Generator
from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper
from sugar_rl.supermimic.hoi_task import (
    TRACKER_NEUTRAL_OBJ_9,
    TRACKER_OBS_DIM,
    RefFrame,
    SugarHOITask,
    preprocess_tracker_obj_9,
)
from sugar_rl.supermimic.networks import EncDecSuperMimicPolicy, SuperMimicPolicy
from sugar_rl.supermimic.rotations import quat_mul, quat_to_rotmat, sugar_rot6d_from_mat
from sugar_rl.supermimic.trainer import load_supermimic_policy
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics


def _yaw_quat_t(deg: float) -> torch.Tensor:
    r = math.radians(deg)
    return torch.tensor([[math.cos(0.5 * r), 0.0, 0.0, math.sin(0.5 * r)]], dtype=torch.float32)


def test_tracker_c2_and_empty_obj_decoupling() -> None:
    torch.manual_seed(0)
    pol = EncDecSuperMimicPolicy(
        obs_dim=TRACKER_OBS_DIM,
        action_dim=29,
        enc_hidden_dims=(64, 64),
        dec_hidden_dims=(64, 64),
        empty_obj_mask=True,
        c2_canonicalize_obj=True,
    ).eval()

    # 1. Exact empty-hand far-field invariance (contact=0, d_xy >= 0.85m)
    base_obs = torch.randn(4, TRACKER_OBS_DIM)
    base_obs[:, 35] = 0.0  # empty-handed
    obs_a = base_obs.clone()
    obs_b = base_obs.clone()
    obs_a[:, 501:504] = torch.tensor([1.2, 0.9, -0.5])
    obs_a[:, 504:510] = sugar_rot6d_from_mat(quat_to_rotmat(_yaw_quat_t(25.0)))
    obs_b[:, 501:504] = torch.tensor([-1.8, -1.5, -0.2])
    obs_b[:, 504:510] = sugar_rot6d_from_mat(quat_to_rotmat(_yaw_quat_t(-140.0)))

    act_a = pol.act_inference(obs_a)
    act_b = pol.act_inference(obs_b)
    assert torch.allclose(act_a, act_b, atol=1e-6), f"Far empty-hand actions differed: {(act_a - act_b).abs().max()}"

    # 2. Exact C2 180-deg invariance near box (contact=0, d_xy=0.45m)
    obs_c0 = base_obs.clone()
    obs_c180 = base_obs.clone()
    obs_c0[:, 501:504] = torch.tensor([0.45, 0.05, -0.40])
    obs_c180[:, 501:504] = torch.tensor([0.45, 0.05, -0.40])
    q_box = _yaw_quat_t(32.0)
    q_box_180 = quat_mul(q_box, _yaw_quat_t(180.0))
    obs_c0[:, 504:510] = sugar_rot6d_from_mat(quat_to_rotmat(q_box))
    obs_c180[:, 504:510] = sugar_rot6d_from_mat(quat_to_rotmat(q_box_180))
    act_c0 = pol.act_inference(obs_c0)
    act_c180 = pol.act_inference(obs_c180)
    assert torch.allclose(act_c0, act_c180, atol=1e-6), f"C2 actions differed: {(act_c0 - act_c180).abs().max()}"

    # 3. Exact parity between forward_mean_and_residual(obs_510) and forward_from_latent(z, state_474, contact_cmd)
    z = pol.encode_goal(obs_a)
    act_from_lat, _ = pol.forward_from_latent(z, obs_a[:, 36:], contact_cmd=obs_a[:, 35:36])
    assert torch.allclose(act_a, act_from_lat, atol=1e-6), "forward_from_latent parity mismatch!"

    # 4. In-contact (contact=1) preserves real obj_pos_b even if far
    obs_hold1 = obs_a.clone()
    obs_hold2 = obs_b.clone()
    obs_hold1[:, 35] = 1.0
    obs_hold2[:, 35] = 1.0
    out_h1 = preprocess_tracker_obj_9(obs_hold1[:, 501:510], obs_hold1[:, 35:36], empty_obj_mask=True, c2_canonicalize_obj=True)
    assert torch.allclose(out_h1[:, :3], obs_hold1[:, 501:504], atol=1e-6), "In-contact obj_pos_b was altered!"

    # 5. Checkpoint save/load round-trip preserves flags
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "trk_v35.pt"
        torch.save(
            {
                "policy_arch": "enc_dec",
                "obs_dim": TRACKER_OBS_DIM,
                "action_dim": 29,
                "goal_dim": 36,
                "latent_dim": 32,
                "enc_hidden_dims": (64, 64),
                "dec_hidden_dims": (64, 64),
                "use_ref_residual": False,
                "legs_use_residual": False,
                "empty_obj_mask": True,
                "c2_canonicalize_obj": True,
                "policy_state_dict": pol.state_dict(),
            },
            ckpt_p,
        )
        loaded = load_supermimic_policy(ckpt_p, device="cpu")
        assert loaded.empty_obj_mask is True and loaded.c2_canonicalize_obj is True
        assert torch.allclose(loaded.act_inference(obs_a), act_a, atol=1e-6)


def test_dynamic_turn_relax_hip_yaw() -> None:
    urdf_p = _FUSION_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf"
    fk = FastTreeKinematics(urdf_or_xml_path=urdf_p if urdf_p.is_file() else None)
    task_fixed = SugarHOITask(fk, "CarryBox", hip_yaw_weight=12.0, turn_relax_hip_yaw=False)
    task_relax = SugarHOITask(fk, "CarryBox", hip_yaw_weight=12.0, turn_relax_hip_yaw=True)

    B = 2
    s_prev = torch.zeros(B, 84)
    s_prev[:, 2] = 0.75
    s_prev[:, 3] = 1.0
    s_prev[:, 74] = 1.0
    s_next = s_prev.clone()
    # Induce identical toe-in error on both batch items
    s_next[:, 7 + task_fixed._l_hip_yaw_idx] = -0.15
    s_next[:, 7 + task_fixed._r_hip_yaw_idx] = +0.15

    ref = RefFrame(
        joint_pos=torch.zeros(B, 29),
        joint_vel=torch.zeros(B, 29),
        body_pos_w=torch.zeros(B, 14, 3),
        body_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).repeat(B, 14, 1),
        body_lin_vel_w=torch.zeros(B, 14, 3),
        body_ang_vel_w=torch.zeros(B, 14, 3),
        obj_pos_w=torch.zeros(B, 3),
        obj_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 4).repeat(B, 1),
        obj_lin_vel_w=torch.zeros(B, 3),
        obj_ang_vel_w=torch.zeros(B, 3),
        contact_label=torch.zeros(B),
    )
    # Row 0: straight walk (w_z = 0.0); Row 1: sharp pivot turn (w_z = 0.70 rad/s)
    ref.body_ang_vel_w[0, 0, 2] = 0.0
    ref.body_ang_vel_w[1, 0, 2] = 0.70

    a = torch.zeros(B, 29)
    r_fix, _, _ = task_fixed.compute_reward_and_termination(s_prev, s_next, a, a, ref_cur=ref, imagination_shaping=True)
    r_rel, _, _ = task_relax.compute_reward_and_termination(s_prev, s_next, a, a, ref_cur=ref, imagination_shaping=True)

    # Row 0 (straight) must be identical; Row 1 (pivot) must be significantly less penalized (higher reward)
    assert abs(float(r_fix[0] - r_rel[0])) < 1e-6, "Straight-walk hip_yaw penalty changed!"
    assert float(r_rel[1] - r_fix[1]) > 0.01, "Turn-relax failed to soften hip_yaw penalty during sharp pivot!"


def test_yaw_free_c2_generator() -> None:
    torch.manual_seed(0)
    shape_meta = {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}}
    enc = GeneratorStateObsEncoder(
        shape_meta=shape_meta,
        feature_dim=64,
        use_last_action=True,
        use_target=True,
        use_proprio=False,
        use_goal_delta=True,
        use_target_ori=False,
    )
    assert enc.target_state_net[0].in_features == 3

    sched = DDIMScheduler(num_train_timesteps=20, beta_schedule="squaredcos_cap_v2", prediction_type="epsilon")
    gen = Generator(
        shape_meta=shape_meta,
        noise_scheduler=sched,
        obs_encoder=enc,
        num_inference_steps=4,
        n_layer=2,
        n_head=4,
        use_attn_mask=True,
        obj_pos_noise_std=0.02,
        obj_ori_noise_std=0.03,
        target_pos_noise_std=0.015,
    )

    B = 8
    fake_data = {
        "obj_pos_b": torch.randn(B, 1, 3),
        "obj_ori_b": torch.randn(B, 1, 6),
        "target_obj_pos_b": torch.randn(B, 1, 3),
        "target_obj_ori_b": torch.randn(B, 1, 6),
        "last_action": torch.randn(B, 1, 36),
        "action": torch.randn(B, 8, 36),
    }
    norm = LinearNormalizer()
    norm.fit({k: v.reshape(-1, v.shape[-1]) for k, v in fake_data.items()})
    gen.set_normalizer(norm)

    # 1. compute_loss backward works cleanly with noise enabled
    batch = {
        "obs": {k: v for k, v in fake_data.items() if k != "action"},
        "action": fake_data["action"],
    }
    loss = gen.compute_loss(batch, training=True)
    assert torch.isfinite(loss)
    loss.backward()

    # 2. Target orientation invariance (yaw-free): changing target_obj_ori_b produces IDENTICAL obs_tokens!
    gen.eval()
    obs1 = {k: v.clone() for k, v in batch["obs"].items()}
    obs2 = {k: v.clone() for k, v in batch["obs"].items()}
    obs2["target_obj_ori_b"] = -obs2["target_obj_ori_b"] + 0.5
    n1 = gen._append_goal_delta(obs1, gen.normalizer.normalize(obs1))
    n2 = gen._append_goal_delta(obs2, gen.normalizer.normalize(obs2))
    t1 = gen.obs_encoder(n1, training=False)
    t2 = gen.obs_encoder(n2, training=False)
    assert torch.allclose(t1, t2, atol=1e-6), "Yaw-free encoder still depends on target_obj_ori_b!"

    # 2b. Inference-time `drop_last_action=True` makes prediction strictly invariant to `last_action`!
    obs3 = {k: v.clone() for k, v in batch["obs"].items()}
    obs3["last_action"] = -obs3["last_action"] * 2.5 + 0.7
    torch.manual_seed(123)
    p1 = gen.predict_action(obs1, drop_last_action=True)
    torch.manual_seed(123)
    p3 = gen.predict_action(obs3, drop_last_action=True)
    assert torch.allclose(p1, p3, atol=1e-5), f"drop_last_action=True leaked last_action: {(p1 - p3).abs().max()}"

    # 3. C2 parity between sugar_il_wrapper and process_tracker_rollout numpy helper
    q_a = _yaw_quat_t(145.0).unsqueeze(1)  # (1, 1, 4), r00 < 0
    q_b = quat_mul(_yaw_quat_t(145.0), _yaw_quat_t(180.0)).unsqueeze(1)  # r00 > 0
    o6_a = GeneratorWrapper.quat_to_6d_rotation_col(q_a)
    o6_b = GeneratorWrapper.quat_to_6d_rotation_col(q_b)
    np_a = _canonicalize_rot6d_c2_np(o6_a.numpy())
    np_b = _canonicalize_rot6d_c2_np(o6_b.numpy())
    assert np.allclose(np_a, np_b, atol=1e-6) and np_a[0, 0, 0] > 0.0


def test_v35_660_dataset_specs_and_synthesis() -> None:
    import json
    import pickle

    # Build a minimal synthetic base_src with 77 baseline pairs so full 330-pair spec builder &
    # real Group B/C/D trajectory synthesis run cleanly even on laptops without raw datasets!
    with tempfile.TemporaryDirectory() as td:
        tmp_base = Path(td)
        mf_entries = []
        splits_a = [("train", "sub_tr")] * 58 + [("val", "sub_va")] * 12 + [("test", "sub_te")] * 7
        for i, (sp, subj) in enumerate(splits_a):
            cname = f"data_{2 * i:03d}"
            cdir = tmp_base / cname
            cdir.mkdir(parents=True, exist_ok=True)
            bpos = np.zeros((4, 14, 3), dtype=np.float32)
            bquat = np.zeros((4, 14, 4), dtype=np.float32)
            bquat[:, :, 0] = 1.0
            np.savez(cdir / "robot_50hz.npz", body_pos_w=bpos, body_quat_w=bquat)
            obj_t = np.array([[1.2, 0.0, 0.14], [1.2, 0.0, 0.14], [2.4, 0.0, 0.14], [2.4, 0.0, 0.14]], dtype=np.float32)
            obj_r = np.broadcast_to(np.eye(3, dtype=np.float32), (4, 3, 3)).copy()
            with open(cdir / "obj_motion_global_50hz.pkl", "wb") as pf:
                pickle.dump({"obj_trans": obj_t, "obj_rot": obj_r}, pf)
            mf_entries.append({"clip_name": cname, "split": sp, "subject": subj, "parent_id": f"base_{i:03d}"})
        mf_data = {
            "clips": {
                sp: [e for e in mf_entries if e["split"] == sp]
                for sp in ("train", "val", "test")
            }
        }
        (tmp_base / "manifest.json").write_text(json.dumps(mf_data), encoding="utf-8")

        specs = build_all_660_v35_omni_pair_specs(base_src_dir=tmp_base, seed=20261223)
        assert len(specs) == 330, f"Expected 330 pairs (660 clips), got {len(specs)}"
        splits = {s: sum(1 for sp in specs if sp["split"] == s) for s in ("train", "val", "test")}
        assert splits == {"train": 268, "val": 34, "test": 28}, f"Unexpected splits: {splits}"
        fams = {}
        for sp in specs:
            fams[sp["family"]] = fams.get(sp["family"], 0) + 1
        assert fams == {
            "baseline_straight_v35": 77,
            "steered_omni_v35": 110,
            "turn_in_place_v35": 63,
            "roundtrip_return_v35": 80,
        }, f"Unexpected families: {fams}"

        # Real full-physics synthesis across ALL 4 groups (A, B, C, and all 3 Group D quadrants!)
        for idx in (0, 80, 145, 200, 250, 265, 285):
            sp = dict(specs[idx], v34_human=True)
            pair = synthesize_clip_pair_worker(sp)
            assert len(pair) == 2
            for item in pair:
                assert item["T"] > 200
                for arr_k in ("rpos", "rquat", "jp_bfs", "opos", "orot"):
                    assert np.all(np.isfinite(item[arr_k])), f"Non-finite {arr_k} in {sp['pair_id']}"


def test_legacy_v34b_checkpoints_backward_compat() -> None:
    trk_p = _FUSION_ROOT / "outputs" / "CarryBox_sm_v3_4b_ft" / "ckpts" / "tracker.pt"
    gen_p = _FUSION_ROOT / "outputs" / "CarryBox_sm_v3_4b_ft" / "ckpts" / "generator_54d_v3_4_goaldelta.ckpt"
    gen_v35_p = _FUSION_ROOT / "outputs" / "CarryBox_sm_v3_5_omni" / "ckpts" / "generator_48d_v3_5_omni.ckpt"
    if trk_p.is_file():
        pol = load_supermimic_policy(trk_p, device="cpu")
        assert pol.empty_obj_mask is False and pol.c2_canonicalize_obj is False
        out = pol.act_inference(torch.zeros(1, TRACKER_OBS_DIM))
        assert out.shape == (1, 29) and torch.all(torch.isfinite(out))
    if gen_p.is_file():
        gw = GeneratorWrapper.load(str(gen_p), device="cpu")
        assert gw.use_target_ori is True and gw.c2_canonicalize_obj is False and gw.c2_canonicalize_target is False
    if gen_v35_p.is_file():
        gw35 = GeneratorWrapper.load(str(gen_v35_p), device="cpu")
        assert gw35.use_target_ori is False and gw35.c2_canonicalize_obj is True and gw35.c2_canonicalize_target is False


def test_v35b_c2_target_ori_and_surgical_warmstart() -> None:
    import dill
    from omegaconf import OmegaConf
    from sugar_il.policy.generator import surgically_expand_generator_state_dict
    from sugar_il.wrapper.sugar_il_wrapper import fold_target_rot6d_c2_to_obj_np as _fold_target_rot6d_c2_to_obj_np

    torch.manual_seed(7)
    shape_meta = {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}}

    # 1. Base 48D Yaw-Free (10-D goal_delta) Generator -> save checkpoint for surgical warm-start
    enc_48 = GeneratorStateObsEncoder(
        shape_meta=shape_meta,
        feature_dim=64,
        use_last_action=True,
        use_target=True,
        use_proprio=False,
        use_goal_delta=True,
        use_target_ori=False,
        use_c2_ori_delta=False,
    )
    sched_48 = DDIMScheduler(num_train_timesteps=20, beta_schedule="squaredcos_cap_v2", prediction_type="epsilon")
    gen_48 = Generator(
        shape_meta=shape_meta,
        noise_scheduler=sched_48,
        obs_encoder=enc_48,
        num_inference_steps=4,
        n_layer=2,
        n_head=4,
        use_attn_mask=True,
    )
    B = 6
    q_obj = _yaw_quat_t(20.0).unsqueeze(1).repeat(B, 1, 1)
    q_tgt = _yaw_quat_t(55.0).unsqueeze(1).repeat(B, 1, 1)
    q_tgt_180 = quat_mul(_yaw_quat_t(55.0), _yaw_quat_t(180.0)).unsqueeze(1).repeat(B, 1, 1)
    q_tgt_other = _yaw_quat_t(-15.0).unsqueeze(1).repeat(B, 1, 1)

    o6 = GeneratorWrapper.quat_to_6d_rotation_col(q_obj)
    t6 = GeneratorWrapper.quat_to_6d_rotation_col(q_tgt)
    t6_180 = GeneratorWrapper.quat_to_6d_rotation_col(q_tgt_180)
    assert np.allclose(_fold_target_rot6d_c2_to_obj_np(o6.numpy(), t6.numpy()), _fold_target_rot6d_c2_to_obj_np(o6.numpy(), t6_180.numpy()), atol=1e-6)

    fake_data = {
        "obj_pos_b": torch.randn(B, 1, 3),
        "obj_ori_b": o6,
        "target_obj_pos_b": torch.randn(B, 1, 3),
        "target_obj_ori_b": torch.cat([t6[:3], -t6[3:]], dim=0),
        "last_action": torch.randn(B, 1, 36),
        "action": torch.randn(B, 8, 36),
    }
    norm = LinearNormalizer()
    norm.fit({k: v.reshape(-1, v.shape[-1]) for k, v in fake_data.items()})
    gen_48.set_normalizer(norm)
    gen_48.eval()

    with tempfile.TemporaryDirectory() as td:
        base_ckpt = Path(td) / "base_48d.ckpt"
        cfg_48 = OmegaConf.create({
            "n_obs_steps": 1,
            "n_action_steps": 8,
            "use_target": True,
            "use_last_action": True,
            "use_proprio": False,
            "use_goal_delta": True,
            "use_c2_ori_delta": False,
            "use_target_ori": False,
            "c2_canonicalize_obj": True,
            "c2_canonicalize_target": False,
            "training": {"use_ema": True, "seed": 7, "resume": False},
            "policy": {"start_ckpt_path": None},
        })
        with open(base_ckpt, "wb") as f:
            torch.save({"cfg": cfg_48, "state_dicts": {"model": gen_48.state_dict(), "ema_model": gen_48.state_dict()}, "pickles": {}}, f, pickle_module=dill)

        # 2. Surgically warm-start 54D C2-Ori (13-D goal_delta) Generator from 48D base_ckpt!
        enc_54 = GeneratorStateObsEncoder(
            shape_meta=shape_meta,
            feature_dim=64,
            use_last_action=True,
            use_target=True,
            use_proprio=False,
            use_goal_delta=True,
            use_target_ori=True,
            use_c2_ori_delta=True,
        )
        sched_54 = DDIMScheduler(num_train_timesteps=20, beta_schedule="squaredcos_cap_v2", prediction_type="epsilon")
        gen_54 = Generator(
            shape_meta=shape_meta,
            noise_scheduler=sched_54,
            obs_encoder=enc_54,
            num_inference_steps=4,
            n_layer=2,
            n_head=4,
            use_attn_mask=True,
        )
        merged_sd, expanded = surgically_expand_generator_state_dict(gen_54.state_dict(), gen_48.state_dict())
        assert len(expanded) == 2, f"Expected 2 expanded encoder layers, got {expanded}"
        gen_54.load_state_dict(merged_sd, strict=True)
        gen_54.set_normalizer(norm)
        gen_54.eval()
        cfg_54 = OmegaConf.create({
            "n_obs_steps": 1,
            "n_action_steps": 8,
            "use_target": True,
            "use_last_action": True,
            "use_proprio": False,
            "use_goal_delta": True,
            "use_c2_ori_delta": True,
            "use_target_ori": True,
            "c2_canonicalize_obj": True,
            "c2_canonicalize_target": True,
            "training": {"use_ema": True, "seed": 7, "resume": False},
            "policy": {
                "shape_meta": shape_meta,
                "noise_scheduler": {
                    "_target_": "diffusers.DDIMScheduler",
                    "num_train_timesteps": 20,
                    "beta_start": 0.0001,
                    "beta_end": 0.02,
                    "beta_schedule": "squaredcos_cap_v2",
                    "clip_sample": True,
                    "set_alpha_to_one": True,
                    "steps_offset": 0,
                    "prediction_type": "epsilon",
                },
                "obs_encoder": {
                    "feature_dim": 64,
                    "use_goal_delta": True,
                    "use_target_ori": True,
                    "use_c2_ori_delta": True,
                },
                "num_inference_steps": 4,
                "n_layer": 2,
                "n_head": 4,
                "p_drop_attn": 0.1,
                "use_attn_mask": True,
            },
        })
        assert gen_54.obs_encoder.target_state_net[0].in_features == 9
        assert gen_54.obs_encoder.goal_delta_net[0].in_features == 13

        # 2a. Zero-disturbance step-0 equivalence: before gradient updates, 54D prediction == 48D prediction!
        obs_eval = {k: v.clone() for k, v in fake_data.items() if k != "action"}
        torch.manual_seed(999)
        pred_48 = gen_48.predict_action(obs_eval)
        torch.manual_seed(999)
        pred_54 = gen_54.predict_action(obs_eval)
        assert torch.allclose(pred_48, pred_54, atol=1e-5), f"Warm-start disturbed step-0 output: {(pred_48 - pred_54).abs().max()}"

        # 2b. Step-1 gradient flow into newly expanded orientation columns (`[:, 3:9]` and `[:, 10:13]`)
        gen_54.train()
        loss_54 = gen_54.compute_loss({"obs": obs_eval, "action": fake_data["action"]}, training=True)
        loss_54.backward()
        g_tgt_new = gen_54.obs_encoder.target_state_net[0].weight.grad[:, 3:9]
        g_del_new = gen_54.obs_encoder.goal_delta_net[0].weight.grad[:, 10:13]
        assert g_tgt_new is not None and float(g_tgt_new.abs().max()) > 1e-6, "Zero gradient on new target_ori columns!"
        assert g_del_new is not None and float(g_del_new.abs().max()) > 1e-6, "Zero gradient on new c2_ori_delta columns!"

        # 3. Verify GeneratorWrapper exact C2 180-deg target invariance + sensitivity to 70-deg target rotation
        # Inject non-zero random weights into orientation columns so orientation actively modulates tokens
        with torch.no_grad():
            gen_54.obs_encoder.target_state_net[0].weight[:, 3:9].normal_(0.0, 0.25)
            gen_54.obs_encoder.goal_delta_net[0].weight[:, 10:13].normal_(0.0, 0.25)
        gen_54.eval()
        c2_ckpt = Path(td) / "v35b_c2ori.ckpt"
        with open(c2_ckpt, "wb") as f:
            torch.save({"cfg": cfg_54, "state_dicts": {"model": gen_54.state_dict(), "ema_model": gen_54.state_dict()}, "pickles": {}}, f, pickle_module=dill)

        gw_c2 = GeneratorWrapper.load(str(c2_ckpt), device="cpu")
        assert gw_c2.use_target_ori is True and gw_c2.c2_canonicalize_target is True and gw_c2.use_c2_ori_delta is True
        g_obs_0 = GeneratorObs(
            obj_pos_b=fake_data["obj_pos_b"],
            obj_ori_b=q_obj,
            joint_pos=torch.zeros(B, 1, 29),
            project_gravity=torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).repeat(B, 1, 1),
            target_obj_pos_b=fake_data["target_obj_pos_b"],
            target_obj_ori_b=q_tgt,
            last_command=fake_data["last_action"],
        )
        g_obs_180 = GeneratorObs(
            obj_pos_b=fake_data["obj_pos_b"],
            obj_ori_b=q_obj,
            joint_pos=torch.zeros(B, 1, 29),
            project_gravity=torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).repeat(B, 1, 1),
            target_obj_pos_b=fake_data["target_obj_pos_b"],
            target_obj_ori_b=q_tgt_180,
            last_command=fake_data["last_action"],
        )
        g_obs_diff = GeneratorObs(
            obj_pos_b=fake_data["obj_pos_b"],
            obj_ori_b=q_obj,
            joint_pos=torch.zeros(B, 1, 29),
            project_gravity=torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).repeat(B, 1, 1),
            target_obj_pos_b=fake_data["target_obj_pos_b"],
            target_obj_ori_b=q_tgt_other,
            last_command=fake_data["last_action"],
        )
        torch.manual_seed(42)
        act_0 = gw_c2.predict(g_obs_0)
        torch.manual_seed(42)
        act_180 = gw_c2.predict(g_obs_180)
        torch.manual_seed(42)
        act_diff = gw_c2.predict(g_obs_diff)
        assert torch.allclose(act_0, act_180, atol=1e-5), f"C2 180-deg target was not invariant: {(act_0 - act_180).abs().max()}"
        assert float((act_0 - act_diff).abs().max()) > 1e-3, "C2-Ori Generator ignored 70-deg target yaw difference!"


if __name__ == "__main__":
    test_tracker_c2_and_empty_obj_decoupling()
    print("[PASS] test_tracker_c2_and_empty_obj_decoupling")
    test_dynamic_turn_relax_hip_yaw()
    print("[PASS] test_dynamic_turn_relax_hip_yaw")
    test_yaw_free_c2_generator()
    print("[PASS] test_yaw_free_c2_generator")
    test_v35_660_dataset_specs_and_synthesis()
    print("[PASS] test_v35_660_dataset_specs_and_synthesis")
    test_legacy_v34b_checkpoints_backward_compat()
    print("[PASS] test_legacy_v34b_checkpoints_backward_compat")
    test_v35b_c2_target_ori_and_surgical_warmstart()
    print("[PASS] test_v35b_c2_target_ori_and_surgical_warmstart")
    print("ALL v3.5 & v3.5b UPGRADE TESTS PASSED!")
