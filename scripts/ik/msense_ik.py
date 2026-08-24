"""From-scratch SMPL IK for MSense MS ADLs (APDM Opal sensors).

Designed to bypass the existing 13-IMU IK's quirks when applied to APDM data.
Two goals:

1. **Clean visuals**: the rendered SMPL mesh shows a person walking forward
   in the trajectory direction with anatomically plausible joint articulation
   throughout the trial. No torso twist artifacts, no feet at weird angles.

2. **Feature-extractable poses**: SMPL local rotations + joint positions
   preserve the real sensor-derived joint angles (hip flexion, knee flexion,
   ankle dorsi/plantarflexion) so downstream feature extractors can pull
   gait kinematics.

Approach
--------
- 8 APDM Opal IMUs map to SMPL bones via an explicit calibration step at
  the sway/still period. Each sensor's still orientation is taken to
  represent its bone in the SMPL canonical T-pose.
- All joint LOCAL rotations are computed PARENT-RELATIVE (cancels common
  yaw drift in the ENU world frame).
- Pelvis YAW is replaced per-frame with the motion-direction yaw derived
  from the foot-ZUPT pelvis trajectory; pitch and roll are kept from the
  lumbar IMU. The body always faces walking direction, but trunk lean
  during gait is preserved.
- Spine 1/2/3 are locked to identity (the LowerBack-vs-Sternum yaw mismatch
  in the IK is suppressed; subject's torso is treated as rigid relative to
  the pelvis).
- Head, neck, collars, shoulders, elbows, wrists, hands are locked at the
  canonical SMPL "arms-down" rest pose (no IMU input there).
- Foot/ankle rotations: keep flexion component (sagittal-plane rotation
  about the lateral axis), zero out yaw component. Foot stays facing along
  body forward direction during stance.
- Pelvis position from foot ZUPT integration (drift-free thanks to stance
  anchoring).

Outputs (NPZ schema, compatible with WG transpose_smpl_ik/*_ik_zupt.npz):
- ``pose``       (T, 24, 3, 3)  local SMPL rotations
- ``joint_pos``  (T, 24, 3)     world-frame joint positions
- ``tran``       (T, 3)         pelvis trajectory
- ``fps``                       output frame rate
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


# ── APDM placement → SMPL bone mapping ──────────────────────────────────
# APDM "Label 0" / "Label 1" string → (joint index, role)
APDM_BONE = {
    "LUMBAR":          (0, "pelvis"),     # joint 0 (Pelvis)
    "STERNUM":         (9, "spine3"),     # joint 9 (Spine3) — used for trunk pitch only
    "LEFT_UPPER_LEG":  (1, "L_hip"),      # joint 1 (L_Hip)
    "RIGHT_UPPER_LEG": (2, "R_hip"),
    "LEFT_LOWER_LEG":  (4, "L_knee"),     # joint 4 (L_Knee)
    "RIGHT_LOWER_LEG": (5, "R_knee"),
    "LEFT_FOOT":       (7, "L_ankle"),    # joint 7 (L_Ankle)
    "RIGHT_FOOT":      (8, "R_ankle"),
}


# ── SMPL hierarchy ───────────────────────────────────────────────────────
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14,
                 16, 17, 18, 19, 20, 21]


# ── H5 reader (mirrors msense_adapter but kept self-contained here) ────

def _decode(v) -> str:
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode()
    return str(v)


def _read_apdm(h5_path: Path) -> dict:
    """Read APDM H5 -> {label: {quat_xyzw, accel_sensor, time_us, fs}}."""
    out = {}
    with h5py.File(h5_path, "r") as f:
        for sid in f["Sensors"].keys():
            cfg = f[f"Sensors/{sid}/Configuration"]
            label = (_decode(cfg.attrs.get("Label 1", "")).strip()
                     or _decode(cfg.attrs.get("Label 0", "")).strip())
            label = label.upper().replace(" ", "_")
            if not label:
                continue
            fs = int(cfg.attrs.get("Sample Rate", 128))
            quat_wxyz = f[f"Processed/{sid}/Orientation"][...]
            quat_xyzw = np.asarray(quat_wxyz, dtype=np.float64)[:, [1, 2, 3, 0]]
            accel = f[f"Sensors/{sid}/Accelerometer"][...]
            time_us = f[f"Sensors/{sid}/Time"][...]
            out[label] = {
                "quat_xyzw": quat_xyzw,
                "accel_sensor": np.asarray(accel, dtype=np.float64),
                "time_us": np.asarray(time_us, dtype=np.int64),
                "fs": fs,
            }
    return out


def _resample_quats(quat_xyzw: np.ndarray, t_src: np.ndarray,
                     t_tgt: np.ndarray) -> np.ndarray:
    rs = Rotation.from_quat(quat_xyzw)
    slerp = Slerp(t_src, rs)
    t_clip = np.clip(t_tgt, t_src[0], t_src[-1])
    return slerp(t_clip).as_quat()


# ── ENU → SMPL world rotation builder ───────────────────────────────────
# APDM sensor quaternions express sensor-to-ENU rotation. SMPL canonical
# uses Y up, Z forward (anatomical face direction). We build a per-frame
# rotation that aligns ENU vertical with SMPL +Y and the local walking
# direction with SMPL +Z.

def _enu_to_smpl_rot(walk_dir_enu: np.ndarray) -> np.ndarray:
    """Build a 3x3 rotation taking ENU coords to SMPL coords given a
    horizontal walking direction in ENU. ``walk_dir_enu`` is a unit horizontal
    vector (third component should be ~0)."""
    # SMPL +Y = up = ENU +Z
    y_axis = np.array([0.0, 0.0, 1.0])
    # SMPL +Z = forward = walk_dir_enu
    z_axis = walk_dir_enu / (np.linalg.norm(walk_dir_enu) + 1e-9)
    # SMPL +X = body left (right-handed: X = Y x Z)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis) + 1e-9
    # The matrix has rows = SMPL axes expressed in ENU coords.
    return np.stack([x_axis, y_axis, z_axis], axis=0).astype(np.float64)


# ── Calibration ─────────────────────────────────────────────────────────

def _calibrate(sway_streams: dict, fps: int = 100, win_s: float = 1.0) -> dict:
    """For each labeled sensor in the sway streams, compute the median
    rotation matrix over a 1-second still window picked from the middle of
    the trial. Returns ``{label: R_still_3x3}``."""
    out = {}
    for label, payload in sway_streams.items():
        quat = payload["quat_xyzw"]
        rs = Rotation.from_quat(quat)
        # Use the middle 1 s — Sway is 30+ s of standing, so this is
        # guaranteed-still.
        n = len(quat)
        win = int(payload["fs"] * win_s)
        lo = max(0, n // 2 - win // 2)
        hi = min(n, lo + win)
        R_still = rs[lo:hi].mean().as_matrix()
        out[label] = R_still.astype(np.float64)
    return out


# ── Main IK ─────────────────────────────────────────────────────────────

def run_msense_ik(
    walk_h5: Path,
    sway_h5: Path,
    body_model,
    target_fs: int = 100,
) -> dict:
    """Run the from-scratch APDM IK and return SMPL pose + joint pos + tran.

    Parameters
    ----------
    walk_h5 : Path to the walking-trial APDM .h5
    sway_h5 : Path to the still/sway calibration .h5
    body_model : ``articulate.ParametricModel`` SMPL model
    target_fs : output sample rate (default 100 Hz)

    Returns
    -------
    dict with keys ``pose, joint_pos, tran, fps, n_frames``.
    """
    walk_streams = _read_apdm(walk_h5)
    sway_streams = _read_apdm(sway_h5)

    # Calibration: per-sensor still rotation matrix (in ENU world).
    R_still = _calibrate(sway_streams)

    # Build a unified time base for the walk trial at target_fs.
    any_stream = next(iter(walk_streams.values()))
    t_us = any_stream["time_us"]
    duration_s = float((t_us[-1] - t_us[0]) / 1e6)
    n_tgt = int(np.floor(duration_s * target_fs)) + 1
    t_tgt = np.arange(n_tgt) / target_fs

    # Resample every walk stream onto the target time base.
    walk_R = {}                                                       # label -> (T, 3, 3)
    for label, payload in walk_streams.items():
        q = payload["quat_xyzw"]
        t_local = (payload["time_us"] - payload["time_us"][0]) / 1e6
        q_resampled = _resample_quats(q, t_local, t_tgt)
        walk_R[label] = Rotation.from_quat(q_resampled).as_matrix().astype(np.float64)

    # ── Walking direction (will inform both bone alignment and trajectory) ──
    # First pass at walk axis: PCA on raw foot ZUPT pelv in ENU. Use this to
    # build smpl2imu for the walkway pipeline (which then high-pass-filters
    # lateral X for a clean trajectory).
    raw_pelv_enu = _zupt_via_existing_pipeline(walk_h5, target_fs, n_tgt)
    horiz0 = raw_pelv_enu[:, :2] - raw_pelv_enu[:, :2].mean(axis=0)
    _, _, Vt0 = np.linalg.svd(horiz0, full_matrices=False)
    walk_axis_enu_xy = np.array([Vt0[0, 0], Vt0[0, 1], 0.0], dtype=np.float64)
    early0 = raw_pelv_enu[5 * target_fs] - raw_pelv_enu[0] if n_tgt > 5 * target_fs else raw_pelv_enu[-1] - raw_pelv_enu[0]
    if np.dot(early0[:2], walk_axis_enu_xy[:2]) < 0:
        walk_axis_enu_xy = -walk_axis_enu_xy
    walk_axis_enu = walk_axis_enu_xy

    # Use the walkway pipeline to get the cleaned trajectory in SMPL frame.
    pelv_smpl_clean = _pelvis_traj_smpl_clean(walk_h5, target_fs, n_tgt,
                                                walk_axis_enu)

    # For bone-frame alignment we still want ENU pelvis position (motion-
    # aware yaw will use the SMPL-frame-cleaned trajectory):
    pelv_enu = raw_pelv_enu

    # ── Walking direction in ENU (horizontal PCA on smoothed pelvis) ──
    # Smooth via 1-s moving average to suppress per-step oscillation.
    win = max(1, target_fs)
    pad = np.pad(pelv_enu, ((win, win), (0, 0)), mode="edge")
    cum = np.cumsum(pad, axis=0)
    pelv_smooth = (cum[2 * win:] - cum[: -2 * win]) / (2 * win)
    pelv_smooth = pelv_smooth[: len(pelv_enu)]
    horiz = pelv_smooth[:, :2] - pelv_smooth[:, :2].mean(axis=0)
    _, _, Vt = np.linalg.svd(horiz, full_matrices=False)
    walk_axis_enu = np.array([Vt[0, 0], Vt[0, 1], 0.0], dtype=np.float64)
    # Sign-disambiguate: align with mean horizontal motion in early walk
    early_disp = pelv_smooth[5 * target_fs] - pelv_smooth[0] if n_tgt > 5 * target_fs else pelv_smooth[-1] - pelv_smooth[0]
    if np.dot(early_disp[:2], walk_axis_enu[:2]) < 0:
        walk_axis_enu = -walk_axis_enu

    # ── Per-frame motion direction (preserved through U-turn) ──────────
    velocity = np.gradient(pelv_smooth, axis=0) * target_fs
    velocity[:, 2] = 0
    speed = np.linalg.norm(velocity, axis=1, keepdims=True) + 1e-9
    motion_dir_enu = velocity / speed
    # Hold direction during slow/standing frames so body doesn't spin
    is_moving = speed[:, 0] > 0.10
    last_good = walk_axis_enu.copy()
    for i in range(len(motion_dir_enu)):
        if is_moving[i]:
            last_good = motion_dir_enu[i].copy()
        else:
            motion_dir_enu[i] = last_good

    # ── Per-frame ENU→SMPL rotation (motion-aware) ─────────────────────
    R_enu_to_smpl_per_frame = np.stack(
        [_enu_to_smpl_rot(motion_dir_enu[t]) for t in range(n_tgt)],
        axis=0,
    )

    # ── Bone global rotations in SMPL world ────────────────────────────
    # For each labeled sensor, R_bone_smpl(t) = R_enu_to_smpl(t) @ R_walk(t)
    # @ R_still^-1 @ R_enu_to_smpl(0)^-1 ... we want the bone to be canonical
    # at sway, so:
    #   R_bone_smpl(t) = R_enu_to_smpl(t) @ R_walk(t) @ R_still^-1
    #                                                  @ R_enu_to_smpl_global^-1
    # Using a single global R_enu_to_smpl based on the average walking
    # direction so the calibration alignment is consistent across frames.
    R_enu_to_smpl_global = _enu_to_smpl_rot(walk_axis_enu)

    bone_global = {}                                                  # label -> (T, 3, 3)
    for label, R_w in walk_R.items():
        if label not in R_still:
            continue
        Rs_inv = R_still[label].T
        # bone_smpl(t) = R_enu_to_smpl(t) @ R_w(t) @ R_still^T @ R_enu_to_smpl_global^T
        bone_global[label] = np.einsum(
            "tij,tjk->tik",
            R_enu_to_smpl_per_frame,
            np.einsum("tij,jk->tik", R_w, Rs_inv) @ R_enu_to_smpl_global.T,
        )

    # ── Build R_global per SMPL joint ───────────────────────────────────
    R_global = np.tile(np.eye(3, dtype=np.float64), (n_tgt, 24, 1, 1))
    for label, (joint_idx, _role) in APDM_BONE.items():
        if label in bone_global:
            R_global[:, joint_idx] = bone_global[label]

    # Fill spine joints (3, 6) by interpolating between pelvis (0) and
    # spine3 (9) — but since we lock spine rigid-to-pelvis later, this
    # just inherits pelvis rotation.
    R_global[:, 3] = R_global[:, 0]
    R_global[:, 6] = R_global[:, 0]
    # Force spine3 to match pelvis as well (rigid torso)
    R_global[:, 9] = R_global[:, 0]
    # Neck, collars, head: rigid extension of spine
    R_global[:, 12] = R_global[:, 0]
    R_global[:, 13] = R_global[:, 0]
    R_global[:, 14] = R_global[:, 0]
    R_global[:, 15] = R_global[:, 0]
    # Shoulders, elbows, wrists, hands: arms-down rest pose (relative to
    # collars). Fill with collar rotation @ canonical arm-down.
    Rz_neg90 = Rotation.from_rotvec([0, 0, -np.pi / 2]).as_matrix()
    Rz_pos90 = Rotation.from_rotvec([0, 0, +np.pi / 2]).as_matrix()
    R_global[:, 16] = R_global[:, 13] @ Rz_neg90
    R_global[:, 17] = R_global[:, 14] @ Rz_pos90
    R_global[:, 18] = R_global[:, 16]
    R_global[:, 19] = R_global[:, 17]
    R_global[:, 20] = R_global[:, 18]
    R_global[:, 21] = R_global[:, 19]
    R_global[:, 22] = R_global[:, 20]
    R_global[:, 23] = R_global[:, 21]

    # ── Foot rotation cleanup: drop yaw component ──────────────────────
    # In the body's local frame, the foot bone should not have a free yaw
    # component (foot points forward of body, not laterally). We project
    # each ankle's rotation onto the sagittal-plane (rotation about the
    # body's lateral axis).
    for ankle_idx in (7, 8):
        for t in range(n_tgt):
            # Foot's rotation relative to its parent (knee)
            parent = SMPL_PARENTS[ankle_idx]
            R_parent = R_global[t, parent]
            R_foot_local = R_parent.T @ R_global[t, ankle_idx]
            # Decompose into ZYX euler. The "yaw" (about Y, body up) is
            # what we want to suppress.
            try:
                eul = Rotation.from_matrix(R_foot_local).as_euler("YXZ")
                # Zero out the body-up yaw (first euler in YXZ).
                eul[0] = 0
                R_foot_local_clean = Rotation.from_euler("YXZ", eul).as_matrix()
                R_global[t, ankle_idx] = R_parent @ R_foot_local_clean
            except Exception:
                pass

    # Foot terminal joints (10, 11) inherit from ankle
    R_global[:, 10] = R_global[:, 7]
    R_global[:, 11] = R_global[:, 8]

    # ── Convert global -> local SMPL pose ───────────────────────────────
    R_local = np.tile(np.eye(3, dtype=np.float64), (n_tgt, 24, 1, 1))
    for j in range(24):
        p = SMPL_PARENTS[j]
        if p < 0:
            R_local[:, j] = R_global[:, j]
        else:
            R_local[:, j] = np.einsum(
                "tab,tbc->tac",
                R_global[:, p].transpose(0, 2, 1),
                R_global[:, j],
            )

    # ── Forward kinematics ─────────────────────────────────────────────
    import torch
    pose_t = torch.from_numpy(R_local.astype(np.float32))
    # Use the cleaned (high-pass-filtered) trajectory from the walkway
    # pipeline for tran. It's already in SMPL frame with walking direction
    # = +Z and gravity-removed lateral drift.
    tran_smpl = pelv_smpl_clean.astype(np.float32)
    tran_t = torch.from_numpy(tran_smpl)
    _, joint_pos = body_model.forward_kinematics(pose_t, tran=tran_t)
    joint_pos = joint_pos.cpu().numpy().astype(np.float32)

    # Resample to 60 Hz (match WG IK output convention)
    fps_out = 60
    n_out = int(n_tgt * fps_out / target_fs)
    idx_ds = np.linspace(0, n_tgt - 1, n_out).astype(int)

    return {
        "pose": R_local[idx_ds].astype(np.float32),
        "joint_pos": joint_pos[idx_ds],
        "tran": tran_smpl[idx_ds],
        "fps": np.int64(fps_out),
        "n_frames": np.int64(n_out),
    }


# ── Foot ZUPT pelvis trajectory in ENU ──────────────────────────────────

def _pelvis_traj_smpl_clean(walk_h5: Path, target_fs: int, n_tgt: int,
                              walk_axis_enu: np.ndarray) -> np.ndarray:
    """Wrap walkway-postprocess pelvis-traj logic to produce the cleaned
    (high-pass-filtered) trajectory directly in SMPL frame."""
    # Build smpl2imu using ENU2DIP convention used in the walkway pipeline.
    # The pipeline's _build_smpl2imu_dip needs a CSV path; but we can
    # equivalently build the rotation from walk_axis_enu directly.
    body_up_world_dip = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    # Convert ENU walk axis to DIP (Z negated)
    fwd_world_dip = np.array([walk_axis_enu[0], walk_axis_enu[1], 0.0], dtype=np.float32)
    fwd_world_dip /= np.linalg.norm(fwd_world_dip) + 1e-9
    right_world_dip = np.cross(body_up_world_dip, fwd_world_dip)
    right_world_dip /= np.linalg.norm(right_world_dip) + 1e-9
    smpl2imu = np.stack([right_world_dip, body_up_world_dip, fwd_world_dip], axis=0).astype(np.float32)

    from src.weargait.msense_adapter import apdm_h5_to_imu13_df
    from src.weargait.zupt import foot_positions_zupt
    from scipy.signal import butter, filtfilt
    df = apdm_h5_to_imu13_df(walk_h5, target_fs=target_fs)
    pos_l, _ = foot_positions_zupt(df, "L_DorsalFoot", fs=target_fs, frame_level=True)
    pos_r, _ = foot_positions_zupt(df, "R_DorsalFoot", fs=target_fs, frame_level=True)
    pelv_enu = (pos_l + pos_r) / 2
    b, a = butter(2, 0.8 / (target_fs / 2), btype="low")
    pelv_enu_lp = np.stack([filtfilt(b, a, pelv_enu[:, i]) for i in range(3)], axis=1)
    pelv_dip = pelv_enu_lp.copy()
    pelv_dip[:, 2] *= -1
    pelv_smpl = (smpl2imu @ pelv_dip.T).T
    pelv_smpl -= pelv_smpl[0]
    b_hp, a_hp = butter(2, 0.05 / (target_fs / 2), btype="high")
    pelv_smpl[:, 0] = filtfilt(b_hp, a_hp, pelv_smpl[:, 0])
    if len(pelv_smpl) > n_tgt:
        pelv_smpl = pelv_smpl[:n_tgt]
    elif len(pelv_smpl) < n_tgt:
        pelv_smpl = np.pad(pelv_smpl, ((0, n_tgt - len(pelv_smpl)), (0, 0)),
                             mode="edge")
    return pelv_smpl.astype(np.float64)


def _zupt_via_existing_pipeline(walk_h5: Path, target_fs: int,
                                  n_tgt: int) -> np.ndarray:
    """Use the validated foot-ZUPT from imu13_walkway_postprocess. Returns
    pelvis trajectory in ENU (E, N, U) coords, length n_tgt."""
    from src.weargait.msense_adapter import apdm_h5_to_imu13_df
    from src.weargait.zupt import foot_positions_zupt
    df = apdm_h5_to_imu13_df(walk_h5, target_fs=target_fs)
    pos_l, _ = foot_positions_zupt(df, "L_DorsalFoot", fs=target_fs, frame_level=True)
    pos_r, _ = foot_positions_zupt(df, "R_DorsalFoot", fs=target_fs, frame_level=True)
    pelv_enu = (pos_l + pos_r) / 2
    # Match length
    if len(pelv_enu) > n_tgt:
        pelv_enu = pelv_enu[:n_tgt]
    elif len(pelv_enu) < n_tgt:
        pelv_enu = np.pad(pelv_enu, ((0, n_tgt - len(pelv_enu)), (0, 0)),
                            mode="edge")
    return pelv_enu.astype(np.float64)


def _foot_zupt_pelvis_traj(walk_streams: dict, target_fs: int,
                             t_tgt: np.ndarray) -> np.ndarray:
    """Integrate foot accelerations with stance-phase ZUPT to get drift-free
    foot positions, then average L+R as the pelvis trajectory in ENU."""
    pos_l = _zupt_one_foot(walk_streams.get("LEFT_FOOT"), target_fs, t_tgt)
    pos_r = _zupt_one_foot(walk_streams.get("RIGHT_FOOT"), target_fs, t_tgt)
    if pos_l is None and pos_r is None:
        return np.zeros((len(t_tgt), 3), dtype=np.float64)
    if pos_l is None: return pos_r
    if pos_r is None: return pos_l
    return (pos_l + pos_r) / 2


def _zupt_one_foot(foot_stream: dict, target_fs: int, t_tgt: np.ndarray):
    if foot_stream is None:
        return None
    q = foot_stream["quat_xyzw"]
    a_sensor = foot_stream["accel_sensor"]
    t_local = (foot_stream["time_us"] - foot_stream["time_us"][0]) / 1e6
    # Resample to target grid
    rs = Rotation.from_quat(q)
    slerp = Slerp(t_local, rs)
    t_clip = np.clip(t_tgt, t_local[0], t_local[-1])
    R_resampled = slerp(t_clip).as_matrix()
    from scipy.interpolate import interp1d
    a_resampled = interp1d(
        t_local, a_sensor, axis=0, kind="linear",
        bounds_error=False, fill_value=(a_sensor[0], a_sensor[-1]),
    )(t_tgt)
    # Free acceleration in ENU
    a_world = np.einsum("tij,tj->ti", R_resampled, a_resampled)
    a_world -= np.array([0, 0, 9.81])
    # Stance detection: low acceleration magnitude and low rotation rate
    fs = target_fs
    mag = np.linalg.norm(a_world, axis=1)
    R_diff = np.einsum("tij,tjk->tik", R_resampled[1:].transpose(0, 2, 1), R_resampled[:-1])
    omega = np.linalg.norm(Rotation.from_matrix(R_diff).as_rotvec(), axis=1) * fs
    omega = np.concatenate([[omega[0]], omega])
    stance = (mag < 1.5) & (omega < 1.0)
    # ZUPT integration
    vel = np.zeros_like(a_world)
    pos = np.zeros_like(a_world)
    dt = 1.0 / fs
    for i in range(1, len(a_world)):
        if stance[i]:
            vel[i] = 0
        else:
            vel[i] = vel[i - 1] + a_world[i] * dt
        pos[i] = pos[i - 1] + vel[i] * dt
    return pos
