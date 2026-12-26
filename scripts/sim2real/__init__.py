"""Onboard Unitree G1 EDU (29-DoF) + Orbbec Gemini 335 D2C + Mid-360 Sim2Sim/Sim2Real Perception Stack.

Modules:
- `gemini335_camera`     : Lab-calibrated G1 EDU 35-deg head bracket + Orbbec Gemini 335 D2C intrinsics,
                           extrinsics (`T_torso_color`), 1mm Y16 depth conversion, dual-res crop, and
                           `pyorbbecsdk2` (`g1-sdk311`) V4L2 30fps synchronized D2C hardware reader.
- `kinematics_np`        : Zero-PyTorch/ROS NumPy 29-DoF forward kinematics, gravity alignment, leg floor height,
                           bilateral palm FK box estimator, and sensor extrinsics (`gemini335_d2c`, `mid360_link`).
- `depth_box_perception` : Calibrated Gemini 335 D2C 3D box pose estimator (`0.34x0.30x0.28 m` C2 OBB + L-shape
                           fallback + relocated-box re-acquisition), ground-plane RANSAC check, and Mid-360 LIO mapper.
- `pose_fusion_fsm`      : 50Hz blind-zone state machine (`VISION_TRACK` <-> `BLIND_FK_LOCK` <-> `RELEASE_HOLD`)
                           with C2 (`0 deg == 180 deg`) yaw continuity and split Tracker/Generator filtering.
"""

from __future__ import annotations
