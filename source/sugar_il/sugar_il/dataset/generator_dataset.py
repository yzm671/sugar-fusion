from typing import Dict
import torch
import numpy as np
import copy
from sugar_il.common.pytorch_util import dict_apply
from sugar_il.common.streaming_replay_buffer import StreamingReplayBuffer
from sugar_il.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from sugar_il.model.common.normalizer import LinearNormalizer
from sugar_il.dataset.base_dataset import BaseLowdimDataset
from sugar_il.wrapper.sugar_il_wrapper import fold_target_rot6d_c2_to_obj_np as _fold_target_rot6d_c2_to_obj_np
import torch.nn.functional as F

import numpy as np

def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """ (w, -x, -y, -z)"""
    res = q.copy()
    res[..., 1:] *= -1
    return res

def quat_inv(q: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    # q_inv = q_conjugate / |q|^2
    return quat_conjugate(q) / np.maximum(np.sum(q**2, axis=-1, keepdims=True), eps)

def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    if q1.shape != q2.shape:
        raise ValueError(f"Expected input shape mismatch: {q1.shape} != {q2.shape}")
    
    shape = q1.shape
    q1 = q1.reshape(-1, 4)
    q2 = q2.reshape(-1, 4)
    
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)

    return np.stack([w, x, y, z], axis=-1).reshape(shape)

def quat_apply(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    orig_shape = vec.shape
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    
    xyz = quat[:, 1:]
    t = np.cross(xyz, vec) * 2
    res = vec + quat[:, 0:1] * t + np.cross(xyz, t)
    
    return res.reshape(orig_shape)

def subtract_frame_transforms(
    t01: np.ndarray, q01: np.ndarray, t02: np.ndarray = None, q02: np.ndarray = None
) -> tuple[np.ndarray, np.ndarray]:
    
    q10 = quat_inv(q01)
    if q02 is not None:
        q12 = quat_mul(q10, q02)
    else:
        q12 = q10
        
    if t02 is not None:
        diff_t = t02 - t01
    else:
        diff_t = -t01
        
    t12 = quat_apply(q10, diff_t)
    
    return t12, q12

class GeneratorDataset(BaseLowdimDataset):
    def __init__(self,
            zarr_paths,
            horizon=1,
            n_obs_steps=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            image_size=(518, 518),
            use_last_action=None,
            use_target=None,
            use_proprio: bool = False,
            c2_canonicalize_target: bool = False,
            terminal_upsample_steps: int = 0,
            terminal_upsample_factor: int = 1,
            ori_align_upsample_factor: int = 1,
            ):
        
        super().__init__()

        assert use_last_action is not None, "Must specify use_last_action for GeneratorDataset"
        assert use_target is not None, "Must specify use_target for GeneratorDataset"

        self.image_size = image_size
        
        # Initialize storage lists
        self.replay_buffers = []
        self.train_masks = []
        self.samplers = []
        self.sampler_lens = []
        
        # Determine which observation keys are actually consumed by `_sample_to_data`
        self._active_obs_keys = ['obj_pos_b', 'obj_ori_b']
        if use_last_action:
            self._active_obs_keys.append('last_action')
            if bool(use_proprio):
                self._active_obs_keys.extend(['joint_pos', 'project_gravity'])
        else:
            self._active_obs_keys.extend(['joint_pos', 'project_gravity'])
        if use_target:
            self._active_obs_keys.extend(['target_obj_pos_b', 'target_obj_ori_b'])
        self._sampler_keys = list(self._active_obs_keys) + ['action']

        # Process each zarr file
        for zarr_path in zarr_paths:
            # Create replay buffer and pre-cast arrays to contiguous float32 once in RAM
            replay_buffer = StreamingReplayBuffer.copy_from_path(
                zarr_path, keys=[
                    'obj_pos_b',
                    'obj_ori_b',
                    'joint_pos',
                    'project_gravity',
                    'target_obj_pos_b',
                    'target_obj_ori_b',
                    'action',
                    'last_action',
                    ])
            for k, arr in list(replay_buffer._data.items()):
                if isinstance(arr, np.ndarray) and (arr.dtype != np.float32 or not arr.flags['C_CONTIGUOUS']):
                    replay_buffer._data[k] = np.ascontiguousarray(arr, dtype=np.float32)
            if bool(c2_canonicalize_target) and 'obj_ori_b' in replay_buffer._data and 'target_obj_ori_b' in replay_buffer._data:
                replay_buffer._data['target_obj_ori_b'] = np.ascontiguousarray(
                    _fold_target_rot6d_c2_to_obj_np(
                        replay_buffer._data['obj_ori_b'],
                        replay_buffer._data['target_obj_ori_b'],
                    ),
                    dtype=np.float32,
                )
            self.replay_buffers.append(replay_buffer)
            
            # Create train mask (group by parent motion_id when available to avoid sliding-window leakage)
            val_mask = get_val_mask(
                n_episodes=replay_buffer.n_episodes,
                val_ratio=val_ratio,
                seed=seed,
                group_ids=replay_buffer.meta.get('motion_ids', None),
            )
            train_mask = ~val_mask
            train_mask = downsample_mask(
                mask=train_mask,
                max_n=max_train_episodes,
                seed=seed)
            self.train_masks.append(train_mask)
            # Create sampler (only active keys needed during training)
            sampler = SequenceSampler(
                replay_buffer=replay_buffer,
                sequence_length=horizon,
                pad_before=pad_before,
                pad_after=pad_after,
                keys=self._sampler_keys,
                episode_mask=train_mask,
                # key_first_k=dict(right_cam_img=n_obs_steps, rgbm=n_obs_steps)
                )
            if int(terminal_upsample_steps) > 0 and int(terminal_upsample_factor) > 1 and len(sampler.indices) > 0:
                ep_ends = np.asarray(replay_buffer.episode_ends[:], dtype=np.int64)
                ep_starts = np.concatenate([np.zeros(1, dtype=np.int64), ep_ends[:-1]])
                win_tail = int(terminal_upsample_steps)
                rep = int(terminal_upsample_factor) - 1
                ep_of_win = np.clip(
                    np.searchsorted(ep_ends, sampler.indices[:, 0], side='right'),
                    0,
                    len(ep_ends) - 1,
                )
                win_thresh = np.maximum(ep_starts[ep_of_win], ep_ends[ep_of_win] - win_tail)
                mask_tail = (
                    train_mask[ep_of_win]
                    & (sampler.indices[:, 0] >= win_thresh)
                    & (sampler.indices[:, 1] <= ep_ends[ep_of_win])
                )
                if np.any(mask_tail):
                    tail_idx = sampler.indices[mask_tail]
                    sampler.indices = np.concatenate([sampler.indices] + [tail_idx] * rep, axis=0)
            if int(ori_align_upsample_factor) > 1 and len(sampler.indices) > 0:
                # Upsample loaded near-target yaw-alignment segments (`contact > 0.5`, `d_xy < 0.65m`, `|dpsi_c2| > 20 deg`)
                b0 = sampler.indices[:, 0]
                act_c = replay_buffer._data['action'][b0, 35] > 0.5
                d_xy_s = np.linalg.norm(
                    replay_buffer._data['target_obj_pos_b'][b0, :2] - replay_buffer._data['obj_pos_b'][b0, :2],
                    axis=-1,
                )
                o6 = replay_buffer._data['obj_ori_b'][b0]
                t6 = replay_buffer._data['target_obj_ori_b'][b0]
                cos_d = o6[:, 0] * t6[:, 0] + o6[:, 2] * t6[:, 2]
                sin_d = o6[:, 0] * t6[:, 2] - o6[:, 2] * t6[:, 0]
                dpsi_c2 = 0.5 * np.arctan2(2.0 * sin_d * cos_d, cos_d * cos_d - sin_d * sin_d)
                align_mask = act_c & (d_xy_s < 0.65) & (np.abs(dpsi_c2) > np.radians(20.0))
                if np.any(align_mask):
                    align_idx = sampler.indices[align_mask]
                    rep_align = int(ori_align_upsample_factor) - 1
                    sampler.indices = np.concatenate([sampler.indices] + [align_idx] * rep_align, axis=0)
                    print(
                        f"[GeneratorDataset] Upsampled {len(align_idx)} near-target yaw-alignment windows "
                        f"x{int(ori_align_upsample_factor)} (+{len(align_idx) * rep_align} indices).",
                        flush=True,
                    )
            self.samplers.append(sampler)
            
            # Record sampler length
            self.sampler_lens.append(len(sampler))

        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.n_obs_steps = n_obs_steps
        self.use_last_action = use_last_action
        self.use_target = use_target
        self.use_proprio = bool(use_proprio)
        self.c2_canonicalize_target = bool(c2_canonicalize_target)
        self._gpu_device: torch.device | None = None
        self._gpu_rb: dict[str, torch.Tensor] | None = None
        self._gpu_indices: torch.Tensor | None = None

    def to_gpu_cache(self, device: torch.device) -> bool:
        """Optionally pin the single replay buffer (~0.55 GB) and sampler indices on GPU for zero-PCIe batch gather."""
        if len(self.samplers) != 1 or len(self.replay_buffers) != 1:
            return False
        rb = self.samplers[0].replay_buffer
        self._gpu_device = torch.device(device)
        self._gpu_rb = {
            k: torch.as_tensor(rb[k], dtype=torch.float32, device=self._gpu_device).contiguous()
            for k in self._sampler_keys
        }
        self._gpu_indices = torch.as_tensor(self.samplers[0].indices, dtype=torch.long, device=self._gpu_device).contiguous()
        return True

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.samplers = []
        val_set.train_masks = []
        val_set.sampler_lens = []
        val_set._gpu_device = None
        val_set._gpu_rb = None
        val_set._gpu_indices = None
        
        for i, replay_buffer in enumerate(self.replay_buffers):
            # Create validation set sampler
            sampler = SequenceSampler(
                replay_buffer=replay_buffer,
                sequence_length=self.horizon,
                pad_before=self.pad_before,
                pad_after=self.pad_after,
                keys=self._sampler_keys,
                episode_mask=~self.train_masks[i],
                # key_first_k=dict(right_cam_img=self.n_obs_steps, rgbm=self.n_obs_steps)
                )
            val_set.samplers.append(sampler)
            val_set.train_masks.append(~self.train_masks[i])
            val_set.sampler_lens.append(len(sampler))
            
        return val_set


    def _sample_to_data(self, sample):
        T_slice = slice(self.n_obs_steps)
        obs = {k: np.asarray(sample[k][T_slice], dtype=np.float32) for k in self._active_obs_keys}
        action = np.asarray(sample['action'], dtype=np.float32)
        return {
            'obs': obs,
            'action': action,
        }

    def get_normalizer(self, mode='limits', **kwargs):
        # Merge all data
        actions = []
        last_action = []
        obj_pos_b_list = []
        obj_ori_b_list = []
        joint_pos_list = []
        project_gravity_list = []
        target_obj_pos_b_list = []
        target_obj_ori_b_list = []

        for rb in self.replay_buffers:
            actions.append(rb['action'])
            last_action.append(rb['last_action'])
            obj_pos_b_list.append(rb['obj_pos_b'])
            obj_ori_b_list.append(rb['obj_ori_b'])
            joint_pos_list.append(rb['joint_pos'])
            project_gravity_list.append(rb['project_gravity'])
            target_obj_pos_b_list.append(rb['target_obj_pos_b'])
            target_obj_ori_b_list.append(rb['target_obj_ori_b'])
        data = {
            'action': np.concatenate(actions, axis=0),
            'obj_pos_b': np.concatenate(obj_pos_b_list, axis=0),
            'obj_ori_b': np.concatenate(obj_ori_b_list, axis=0),
            'joint_pos': np.concatenate(joint_pos_list, axis=0),
            'project_gravity': np.concatenate(project_gravity_list, axis=0),
            'target_obj_pos_b': np.concatenate(target_obj_pos_b_list, axis=0),
            'target_obj_ori_b': np.concatenate(target_obj_ori_b_list, axis=0),
            'last_action': np.concatenate(last_action, axis=0),
        }
        
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Find corresponding sampler
        curr_idx = idx
        for i, length in enumerate(self.sampler_lens):
            if curr_idx < length:
                sample = self.samplers[i].sample_sequence(curr_idx)
                break
            curr_idx -= length
            
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, torch.from_numpy)
        return torch_data

    def get_batch(self, indices) -> Dict[str, torch.Tensor]:
        """Vectorized batch gather equivalent to stacking `[self[i] for i in indices]`."""
        if len(self.samplers) != 1:
            items = [self[int(i)] for i in indices]
            return {
                'obs': {
                    k: torch.stack([it['obs'][k] for it in items], dim=0)
                    for k in self._active_obs_keys
                },
                'action': torch.stack([it['action'] for it in items], dim=0),
            }
        if self._gpu_rb is not None and self._gpu_indices is not None:
            idx_t = torch.as_tensor(indices, dtype=torch.long, device=self._gpu_device)
            rows = self._gpu_indices[idx_t]
            bs = rows[:, 0:1]
            be = rows[:, 1:2]
            ss = rows[:, 2:3]
            t_act = torch.arange(self.horizon, dtype=torch.long, device=self._gpu_device).unsqueeze(0)
            pos_act = torch.minimum(torch.maximum(bs + (t_act - ss), bs), be - 1)
            pos_obs = pos_act[:, : self.n_obs_steps]
            obs = {k: self._gpu_rb[k][pos_obs] for k in self._active_obs_keys}
            action = self._gpu_rb['action'][pos_act]
            return {'obs': obs, 'action': action}

        sampler = self.samplers[0]
        rb = sampler.replay_buffer
        idx_arr = np.asarray(indices, dtype=np.int64)
        rows = sampler.indices[idx_arr]  # (B, 4): [bs, be, ss, se]
        bs = rows[:, 0:1]
        be = rows[:, 1:2]
        ss = rows[:, 2:3]

        t_act = np.arange(self.horizon, dtype=np.int64)[None, :]
        pos_act = np.clip(bs + (t_act - ss), bs, be - 1)  # (B, horizon)
        pos_obs = pos_act[:, : self.n_obs_steps]          # (B, n_obs_steps)

        obs = {
            k: torch.from_numpy(np.ascontiguousarray(rb[k][pos_obs]))
            for k in self._active_obs_keys
        }
        action = torch.from_numpy(np.ascontiguousarray(rb['action'][pos_act]))
        return {'obs': obs, 'action': action}

    def __len__(self):
        return sum(self.sampler_lens)
