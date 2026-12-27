"""Calibrated Unitree G1 EDU (29-DoF) + 35-deg Head Bracket + Orbbec Gemini 335 D2C Specification & Driver.

Source of truth: Lab real-robot calibration `G1_EDU_Gemini335_相机参数(2).md`:
1. Hardware & Acquisition (`g1-sdk311`, `pyorbbecsdk2==2.1.3`, `import pyorbbecsdk as ob`, V4L2 backend):
   - Mounted on 35.0-deg rigid head bracket bolted to `torso_link`, G1 port #6 (USB 3.2, 5 Gbit/s).
   - Firmware `1.4.60`, USB VID:PID `2bc5:0800` (select by serial number; never hardcode `/dev/videoN`).
   - Dual stream: Color `YUYV` + Depth `Y16` (`uint16`), both explicitly `30 fps` with frame sync enabled.
   - Depth scale: `1 mm / unit`, `0` = invalid.
   - Hardware/SDK D2C alignment via `ob.AlignFilter(ob.OBStreamType.COLOR_STREAM)` onto undistorted color grid
     -> aligned depth uses the exact color pinhole intrinsics of the same resolution with zero distortion.
2. Calibrated Extrinsic (`T_TORSO_GEMINI335_COLOR`, optical `+X right, +Y down, +Z forward` -> `torso_link`
   `+X forward, +Y left, +Z up`, left-multiplying column vectors in meters):
   - Optical center in `torso_link`: `(0.101633, 0.0, 0.402900) m`, downward pitch `35.0 deg` (`0.6108652 rad`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Any

import numpy as np


# -----------------------------------------------------------------------------
# 1. Calibrated Hardware Constants, Intrinsics & Extrinsics
# -----------------------------------------------------------------------------

GEMINI335_USB_VID_PID: str = "2bc5:0800"
GEMINI335_FIRMWARE_VERSION: str = "1.4.60"
GEMINI335_FPS: int = 30
GEMINI335_DEPTH_MM_PER_UNIT: float = 1.0

# Raw unaligned RGB distortion (`BROWN_CONRADY_K6`: `[k1, k2, p1, p2, k3, k4, k5, k6]`).
# NOTE: After `ob.AlignFilter(ob.OBStreamType.COLOR_STREAM)` onto undistorted color grid, distortion is ALL ZEROS.
GEMINI335_RAW_RGB_DISTORTION_K6 = np.array(
    [0.0072851521, -0.0446232632, -0.0004978505, 0.0000502205, 0.0301347096, 0.0, 0.0, 0.0],
    dtype=np.float64,
)

# Factory unaligned depth optical -> color optical extrinsic (`p_color = R @ p_depth + t_mm`, for reference only;
# NOT applied on D2C-aligned frames).
R_COLOR_FROM_RAW_DEPTH = np.array(
    [
        [0.999992490, 0.000836696, -0.003780913],
        [-0.000841403, 0.999998868, -0.001243481],
        [0.003779868, 0.001246653, 0.999992073],
    ],
    dtype=np.float64,
)
T_COLOR_FROM_RAW_DEPTH_MM = np.array([-14.053206, 0.026480, -1.867472], dtype=np.float64)

# Calibrated mounting pose of color / D2C optical center in `torso_link` (+X fwd, +Y left, +Z up)
GEMINI335_POS_TORSO = np.array([0.101633, 0.0, 0.402900], dtype=np.float64)
GEMINI335_PITCH_DEG: float = 35.0
GEMINI335_PITCH_RAD: float = math.radians(GEMINI335_PITCH_DEG)  # 0.6108652381980153 rad

# World/body-convention quaternion (`+X` optical axis forward, `+Y` left, `+Z` up, e.g. Isaac Lab `convention="world"`)
GEMINI335_BODY_CONV_QUAT_WXYZ = np.array([0.9537170, 0.0, 0.3007058, 0.0], dtype=np.float64)
GEMINI335_BODY_CONV_QUAT_XYZW = np.array([0.0, 0.3007058, 0.0, 0.9537170], dtype=np.float64)

# Exact calibrated homogeneous transform: Color/D2C optical (+X right, +Y down, +Z forward) -> `torso_link`
T_TORSO_GEMINI335_COLOR = np.array(
    [
        [0.0, -0.5735761644, 0.8191522347, 0.101633],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -0.8191522347, -0.5735761644, 0.402900],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class PinholeIntrinsicsSpec:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    d2c_aligned: bool = True

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(0.5 * float(self.width) / float(self.fx)))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(0.5 * float(self.height) / float(self.fy)))

    @property
    def normalized_horizontal_aperture(self) -> float:
        """Isaac Lab normalized horizontal aperture when `focal_length = 1.0`."""
        return float(self.width) / float(self.fx)

    @property
    def normalized_vertical_aperture(self) -> float:
        """Isaac Lab normalized vertical aperture when `focal_length = 1.0`."""
        return float(self.height) / float(self.fy)

    def mujoco_xml_attributes(self, name: str = "gemini335_d2c") -> dict[str, str]:
        """Return exact MuJoCo 3.x/4.x `<camera>` attributes reproducing `(fx, fy, cx, cy)` & `T_TORSO_GEMINI335_COLOR`."""
        # Verified in MuJoCo 4.2: OpenGL pixel center of (u, v) sits at (u + 0.5, v + 0.5) from top-left,
        # and `principalpixel` is `(0.5 * W - (cx + 0.5), 0.5 * H - (cy + 0.5))` in pixels (when sensorsize = 1e-5 * res).
        px = 0.5 * float(self.width) - (float(self.cx) + 0.5)
        py = 0.5 * float(self.height) - (float(self.cy) + 0.5)
        x_ax = T_TORSO_GEMINI335_COLOR[:3, 0]
        y_ax_mj = -T_TORSO_GEMINI335_COLOR[:3, 1]  # MuJoCo camera +Y is image UP (-Y_optical)
        pos = T_TORSO_GEMINI335_COLOR[:3, 3]
        return {
            "name": name,
            "pos": f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}",
            "xyaxes": f"{x_ax[0]:.10g} {x_ax[1]:.10g} {x_ax[2]:.10g} {y_ax_mj[0]:.10f} {y_ax_mj[1]:.10g} {y_ax_mj[2]:.10f}",
            "resolution": f"{self.width} {self.height}",
            "sensorsize": f"{self.width * 1e-5:.5f} {self.height * 1e-5:.5f}",
            "focalpixel": f"{self.fx:.6f} {self.fy:.6f}",
            "principalpixel": f"{px:.6f} {py:.6f}",
        }


# D2C-aligned color/depth intrinsics (distortion = 0)
GEMINI335_D2C_848X480 = PinholeIntrinsicsSpec(
    width=848,
    height=480,
    fx=459.826782,
    fy=460.041077,
    cx=425.798218,
    cy=239.922607,
    d2c_aligned=True,
)
GEMINI335_D2C_640X480 = PinholeIntrinsicsSpec(
    width=640,
    height=480,
    fx=459.826782,
    fy=460.041077,
    cx=321.798218,
    cy=239.922607,
    d2c_aligned=True,
)

# Unaligned raw depth intrinsics (only for reference when D2C is NOT enabled)
GEMINI335_RAW_DEPTH_848X480 = PinholeIntrinsicsSpec(
    width=848,
    height=480,
    fx=411.457367,
    fy=411.457367,
    cx=423.006256,
    cy=239.337524,
    d2c_aligned=False,
)
GEMINI335_RAW_DEPTH_640X480 = PinholeIntrinsicsSpec(
    width=640,
    height=480,
    fx=372.640625,
    fy=372.640625,
    cx=319.100006,
    cy=239.000000,
    d2c_aligned=False,
)


# -----------------------------------------------------------------------------
# 2. Y16 Depth Unit Conversion, YUYV->RGB & Realistic Stereo IR Noise Model
# -----------------------------------------------------------------------------

def yuyv_to_rgb_np(yuyv: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy ITU-R BT.601 `YUYV` (`(H, W, 2)` uint8) -> `RGB` (`(H, W, 3)` uint8) converter (`cv2`-free)."""
    arr = np.asarray(yuyv, dtype=np.uint8)
    H, W = arr.shape[:2]
    pairs = arr.reshape(H, W // 2, 4).astype(np.int32)
    y0 = pairs[:, :, 0]
    u = pairs[:, :, 1] - 128
    y1 = pairs[:, :, 2]
    v = pairs[:, :, 3] - 128

    c0 = np.maximum(0, y0 - 16) * 298
    c1 = np.maximum(0, y1 - 16) * 298
    dr = 409 * v + 128
    dg = -100 * u - 208 * v + 128
    db = 516 * u + 128

    out = np.empty((H, W // 2, 2, 3), dtype=np.uint8)
    out[:, :, 0, 0] = np.clip((c0 + dr) >> 8, 0, 255)
    out[:, :, 0, 1] = np.clip((c0 + dg) >> 8, 0, 255)
    out[:, :, 0, 2] = np.clip((c0 + db) >> 8, 0, 255)
    out[:, :, 1, 0] = np.clip((c1 + dr) >> 8, 0, 255)
    out[:, :, 1, 1] = np.clip((c1 + dg) >> 8, 0, 255)
    out[:, :, 1, 2] = np.clip((c1 + db) >> 8, 0, 255)
    return out.reshape(H, W, 3)


@dataclass(frozen=True)
class Gemini335NoiseConfig:
    """Physical active-IR stereo sensor degradation parameters for Orbbec Gemini 335 (`B=50mm`, D2C `30fps`).

    Models all 4 dominant real-world stereo IR artifacts:
    1. Quadratic disparity depth noise: `sigma_z(z) = base_std_m + quad_std_per_m2 * z^2`
       (50% spatially correlated 3x3 block-matching ripple + 50% per-pixel noise; ~5mm RMS @ 1m, ~14.6mm @ 2m).
    2. Silhouette edge half-occlusion zero holes (`edge_dropout_prob`) along `|grad(z)| > edge_grad_thresh_m`.
    3. Silhouette edge veil / flying pixels (`flying_pixel_prob`) linearly interpolating foreground & background depth.
    4. Weak-texture speckle patch dropouts (`patch_dropout_prob`) + per-pixel invalid holes (`pixel_dropout_prob`)
       + occasional frame sync drop (`frame_drop_prob`).
    """

    base_std_m: float = 0.0018
    quad_std_per_m2: float = 0.0032
    edge_grad_thresh_m: float = 0.060
    edge_dropout_prob: float = 0.38
    flying_pixel_prob: float = 0.16
    patch_dropout_prob: float = 0.018
    pixel_dropout_prob: float = 0.008
    frame_drop_prob: float = 0.02
    rgb_shot_noise_std: float = 6.0
    rgb_gain_jitter: float = 0.06


def simulate_gemini335_depth_noise(
    depth_m: np.ndarray,
    rng: np.random.Generator,
    cfg: Gemini335NoiseConfig | None = None,
    *,
    scale: float = 1.0,
) -> tuple[np.ndarray, bool]:
    """Inject realistic Orbbec Gemini 335 active-IR stereo noise, edge dropouts, flying pixels & holes into `depth_m`.

    Returns `(noisy_depth_y16_mm, frame_dropped)`. When `frame_dropped=True`, returns an all-zero invalid frame.
    """
    c = Gemini335NoiseConfig() if cfg is None else cfg
    sc = max(0.0, float(scale))
    d = np.asarray(depth_m, dtype=np.float32)
    H, W = d.shape[:2]
    if sc <= 0.0:
        return meters_to_depth_y16_mm(d), False

    if c.frame_drop_prob > 0.0 and float(rng.random()) < min(0.25, c.frame_drop_prob * sc):
        return np.zeros((H, W), dtype=np.uint16), True

    out = d.copy()
    valid = np.isfinite(out) & (out >= 0.18) & (out <= 5.50)
    out[~valid] = 0.0
    if not np.any(valid):
        return np.zeros((H, W), dtype=np.uint16), False

    # 1. Detect depth discontinuity boundaries (`|dz| > edge_grad_thresh_m`) for stereo half-occlusion & flying pixels
    d_up = np.roll(out, 1, axis=0)
    d_dn = np.roll(out, -1, axis=0)
    d_lf = np.roll(out, 1, axis=1)
    d_rt = np.roll(out, -1, axis=1)
    d_up[0, :] = out[0, :]
    d_dn[-1, :] = out[-1, :]
    d_lf[:, 0] = out[:, 0]
    d_rt[:, -1] = out[:, -1]

    nb_max = np.maximum(np.maximum(d_up, d_dn), np.maximum(d_lf, d_rt))
    nb_pos = np.where(
        valid,
        np.minimum(
            np.where(d_up > 0.18, d_up, 99.0),
            np.minimum(
                np.where(d_dn > 0.18, d_dn, 99.0),
                np.minimum(np.where(d_lf > 0.18, d_lf, 99.0), np.where(d_rt > 0.18, d_rt, 99.0)),
            ),
        ),
        0.0,
    )
    grad_span = nb_max - nb_pos
    is_edge = valid & (nb_pos < 50.0) & (grad_span > c.edge_grad_thresh_m)

    # 2. Spatially correlated 3x3 block-matching + per-pixel quadratic stereo triangulation noise `sigma(z) = a + b*z^2`
    sigma = (c.base_std_m + c.quad_std_per_m2 * (out * out)) * sc
    gh, gw = (H + 2) // 3, (W + 2) // 3
    coarse_n = rng.standard_normal((gh, gw), dtype=np.float32)
    block_n = np.repeat(np.repeat(coarse_n, 3, axis=0), 3, axis=1)[:H, :W]
    pix_n = rng.standard_normal((H, W), dtype=np.float32)
    out[valid] = out[valid] + sigma[valid] * (0.7071 * block_n[valid] + 0.7071 * pix_n[valid])

    # 3. Silhouette edge veil (flying pixels) & stereo shadow zero-dropouts
    if np.any(is_edge):
        u_edge = rng.random(size=int(np.sum(is_edge)), dtype=np.float32)
        p_drop = min(0.85, c.edge_dropout_prob * sc)
        p_fly = min(0.95 - p_drop, c.flying_pixel_prob * sc)
        edge_vals = out[is_edge]
        fg_vals = nb_pos[is_edge]
        bg_vals = nb_max[is_edge]

        fly_m = (u_edge >= p_drop) & (u_edge < (p_drop + p_fly))
        if np.any(fly_m):
            alpha = rng.uniform(0.22, 0.78, size=int(np.sum(fly_m))).astype(np.float32)
            edge_vals[fly_m] = (1.0 - alpha) * fg_vals[fly_m] + alpha * bg_vals[fly_m]
        edge_vals[u_edge < p_drop] = 0.0
        out[is_edge] = edge_vals

    # 4. Weak-texture 5x5 speckle zero-hole patches + random pixel dropouts
    p_patch = min(0.25, c.patch_dropout_prob * sc)
    if p_patch > 0.0:
        ph, pw = (H + 4) // 5, (W + 4) // 5
        patch_kill = rng.random((ph, pw), dtype=np.float32) < p_patch
        patch_mask = np.repeat(np.repeat(patch_kill, 5, axis=0), 5, axis=1)[:H, :W]
        out[patch_mask] = 0.0
    p_pix = min(0.20, c.pixel_dropout_prob * sc)
    if p_pix > 0.0:
        out[rng.random((H, W), dtype=np.float32) < p_pix] = 0.0

    return meters_to_depth_y16_mm(out), False


def simulate_gemini335_rgb_noise(
    rgb_u8: np.ndarray,
    rng: np.random.Generator,
    cfg: Gemini335NoiseConfig | None = None,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Inject realistic auto-exposure / white-balance per-channel gain jitter + CMOS shot noise into `rgb_u8`."""
    c = Gemini335NoiseConfig() if cfg is None else cfg
    sc = max(0.0, float(scale))
    if sc <= 0.0:
        return rgb_u8
    gains = 1.0 + rng.uniform(-c.rgb_gain_jitter * sc, c.rgb_gain_jitter * sc, size=(1, 1, 3)).astype(np.float32)
    noisy = rgb_u8.astype(np.float32) * gains
    if c.rgb_shot_noise_std > 0.0:
        noisy += rng.normal(0.0, c.rgb_shot_noise_std * sc, size=rgb_u8.shape).astype(np.float32)
    return np.clip(np.rint(noisy), 0.0, 255.0).astype(np.uint8)

def depth_y16_mm_to_meters(depth_y16: np.ndarray) -> np.ndarray:
    """Convert Orbbec Gemini 335 `Y16` (`uint16`, `1 mm/unit`, `0` = invalid) to float32 meters (`0.0` = invalid)."""
    d = np.asarray(depth_y16)
    if np.issubdtype(d.dtype, np.floating):
        # Already in meters (e.g. direct simulation tensor); scrub non-finite / <= 0 to 0.0
        out = d.astype(np.float32, copy=True)
        out[~np.isfinite(out) | (out <= 0.0)] = 0.0
        return out
    out = d.astype(np.float32) * (0.001 * GEMINI335_DEPTH_MM_PER_UNIT)
    out[d == 0] = 0.0
    return out


def meters_to_depth_y16_mm(
    depth_m: np.ndarray,
    *,
    min_valid_m: float = 0.18,
    max_valid_m: float = 5.50,
) -> np.ndarray:
    """Quantize rendered float depth (m) into exact Gemini 335 `Y16` (`uint16`, `1 mm/unit`, `0` = invalid)."""
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d >= float(min_valid_m)) & (d <= float(max_valid_m))
    out = np.zeros(d.shape, dtype=np.uint16)
    out[valid] = np.clip(np.rint(d[valid] * 1000.0), 1.0, 65535.0).astype(np.uint16)
    return out


def crop_d2c_common_424x240(img: np.ndarray) -> tuple[np.ndarray, PinholeIntrinsicsSpec]:
    """Crop `848x480` `[240:480, 212:636]` or `640x480` `[240:480, 108:532]` to identical `424x240` D2C frustum."""
    H, W = img.shape[:2]
    if (W, H) == (848, 480):
        u0, v0 = 212, 240
        base = GEMINI335_D2C_848X480
    elif (W, H) == (640, 480):
        u0, v0 = 108, 240
        base = GEMINI335_D2C_640X480
    else:
        raise ValueError(f"Expected 848x480 or 640x480 D2C image, got {W}x{H}")
    cropped = img[v0 : v0 + 240, u0 : u0 + 424]
    intr_crop = PinholeIntrinsicsSpec(
        width=424,
        height=240,
        fx=base.fx,
        fy=base.fy,
        cx=base.cx - float(u0),  # 213.798218 for BOTH 848x480 and 640x480!
        cy=base.cy - float(v0),  # -0.077393 for BOTH 848x480 and 640x480!
        d2c_aligned=True,
    )
    return cropped, intr_crop


# -----------------------------------------------------------------------------
# 3. Real-Robot `pyorbbecsdk2` (`g1-sdk311`) Synchronized 30fps D2C Reader
# -----------------------------------------------------------------------------

@dataclass
class Gemini335D2CFrame:
    timestamp_s: float
    frame_index: int
    depth_y16_mm: np.ndarray        # (H, W) uint16, 1 mm/unit, 0 = invalid
    depth_m: np.ndarray             # (H, W) float32 meters, 0.0 = invalid
    color_bgr: np.ndarray | None    # (H, W, 3) uint8 undistorted BGR if requested
    intrinsics: PinholeIntrinsicsSpec
    color_rgb: np.ndarray | None = None  # (H, W, 3) uint8 undistorted RGB if requested


class OrbbecGemini335D2CReader:
    """Thread-safe 30fps synchronized YUYV + Y16 D2C reader for Unitree G1 EDU (`g1-sdk311`, `pyorbbecsdk2==2.1.3`).

    - Selects camera strictly by `serial_number` (or first `2bc5:0800` Gemini 335 when `serial_number=None`),
      never hardcoding `/dev/videoN`.
    - Configures `YUYV` color + `Y16` depth explicitly at `30 fps`, enables frame sync, and runs
      `ob.AlignFilter(ob.OBStreamType.COLOR_STREAM)` so depth aligns directly onto the undistorted color grid.
    """

    def __init__(
        self,
        *,
        width: int = 848,
        height: int = 480,
        fps: int = GEMINI335_FPS,
        serial_number: str | None = None,
        decode_color_bgr: bool = False,
    ) -> None:
        if (width, height) == (848, 480):
            self.intrinsics = GEMINI335_D2C_848X480
        elif (width, height) == (640, 480):
            self.intrinsics = GEMINI335_D2C_640X480
        else:
            raise ValueError(f"Unsupported calibrated D2C resolution {width}x{height}; use 848x480 or 640x480.")
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.serial_number = serial_number
        self.decode_color_bgr = bool(decode_color_bgr)

        self._pipeline: Any = None
        self._align_filter: Any = None
        self._running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest_frame: Gemini335D2CFrame | None = None
        self._frame_counter = 0

    def start(self) -> None:
        import pyorbbecsdk as ob  # Imported lazily so Sim2Sim runs without `pyorbbecsdk2` installed locally

        ctx = ob.Context()
        dev_list = ctx.query_devices()
        n_dev = dev_list.get_count()
        if n_dev == 0:
            raise RuntimeError("No Orbbec devices detected on USB bus (check G1 port #6 USB 3.2 connection).")

        device = None
        if self.serial_number:
            device = dev_list.get_device_by_serial_number(str(self.serial_number))
        else:
            for idx in range(n_dev):
                cand = dev_list.get_device_by_index(idx)
                info = cand.get_device_info()
                pid_hex = f"{info.get_vid():04x}:{info.get_pid():04x}".lower()
                if pid_hex == GEMINI335_USB_VID_PID or "335" in str(info.get_name()):
                    device = cand
                    break
            if device is None:
                device = dev_list.get_device_by_index(0)

        self._pipeline = ob.Pipeline(device)
        config = ob.Config()

        color_profiles = self._pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        color_profile = color_profiles.get_video_stream_profile(self.width, self.height, ob.OBFormat.YUYV, self.fps)
        config.enable_stream(color_profile)

        depth_profiles = self._pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        depth_profile = depth_profiles.get_video_stream_profile(self.width, self.height, ob.OBFormat.Y16, self.fps)
        config.enable_stream(depth_profile)

        if hasattr(config, "set_frame_aggregate_output_mode"):
            config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        self._pipeline.enable_frame_sync()
        self._align_filter = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)

        self._pipeline.start(config)
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, name="gemini335_d2c_reader", daemon=True)
        self._thread.start()

    def _capture_loop(self) -> None:
        try:
            import cv2 as _cv2
        except ImportError:
            _cv2 = None

        while self._running and self._pipeline is not None:
            frames = self._pipeline.wait_for_frames(100)
            if frames is None:
                continue
            if frames.get_color_frame() is None or frames.get_depth_frame() is None:
                continue
            cap_ts_s = time.time()
            aligned = self._align_filter.process(frames)
            if aligned is None:
                continue
            aligned_set = aligned.as_frame_set() if hasattr(aligned, "as_frame_set") else aligned
            d_frame = aligned_set.get_depth_frame()
            if d_frame is None:
                continue

            h = int(d_frame.get_height())
            w = int(d_frame.get_width())
            scale = float(d_frame.get_depth_scale()) if hasattr(d_frame, "get_depth_scale") else 1.0
            raw_u16 = np.frombuffer(d_frame.get_data(), dtype=np.uint16).reshape((h, w)).copy()
            if abs(scale - 1.0) > 1e-4:
                raw_u16 = np.rint(raw_u16.astype(np.float32) * scale).astype(np.uint16)
            depth_m = depth_y16_mm_to_meters(raw_u16)

            bgr = None
            rgb = None
            if self.decode_color_bgr:
                c_frame = aligned_set.get_color_frame()
                if c_frame is not None:
                    ch, cw = int(c_frame.get_height()), int(c_frame.get_width())
                    yuyv = np.frombuffer(c_frame.get_data(), dtype=np.uint8).reshape((ch, cw, 2))
                    if _cv2 is not None:
                        bgr = _cv2.cvtColor(yuyv, _cv2.COLOR_YUV2BGR_YUYV)
                        rgb = bgr[:, :, ::-1].copy()
                    else:
                        rgb = yuyv_to_rgb_np(yuyv)
                        bgr = rgb[:, :, ::-1].copy()

            self._frame_counter += 1
            pkt = Gemini335D2CFrame(
                timestamp_s=cap_ts_s,
                frame_index=self._frame_counter,
                depth_y16_mm=raw_u16,
                depth_m=depth_m,
                color_bgr=bgr,
                intrinsics=self.intrinsics,
                color_rgb=rgb,
            )
            with self._lock:
                self._latest_frame = pkt

    def get_latest_frame(self) -> Gemini335D2CFrame | None:
        with self._lock:
            return self._latest_frame

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None
