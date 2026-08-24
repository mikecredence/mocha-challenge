"""One-shot 13-IMU direct-orientation IK proof on hc100_selfpace.

Pipeline:
  1. Load 13 sensor orientations + free-acc from Xsens DOT CSV.
  2. ENU -> DIP coordinate flip.
  3. Auto-detect still window (pelvis low angular velocity).
  4. Per-sensor device2bone via gravity:
     - Anti-gravity direction in sensor frame -> bone +Y (body up).
     - Heading direction from pelvis sensor -> bone +Z (body forward).
     - Other sensors share heading from pelvis (bodies move as a unit at still).
  5. Apply calibration to all frames: R_bone_global = smpl2imu @ R_imu @ device2bone.
  6. Flip detection + correction:
     - For each body sensor at every frame, compare the bone's "up" direction
       to the Forehead sensor's "up". If they disagree (>120 deg), the body
       sensor flipped. Replace its rotation with one that matches the head's
       yaw + the body's actual tilt (sign-corrected).
  7. Slerp smoothing (5-frame median + 7-frame Slerp window).
  8. Map sensors to SMPL bone global orientations.
  9. Convert global -> local SMPL pose.
  10. FK -> joint positions.
  11. Save NPZ + render side-by-side comparison.

Run:
    WEARGAIT_OUTPUT_DIR=$HOME/data/WearGait/results \
      uv run python scripts/imu13_ik_oneshot.py
"""

import os
import sys
import inspect
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

import numpy as np
for _alias, _val in [("int", int), ("float", float), ("bool", bool),
                      ("complex", complex), ("object", object),
                      ("unicode", str), ("str", str)]:
    if not hasattr(np, _alias):
        setattr(np, _alias, _val)

import pandas as pd
import torch
from scipy.spatial.transform import Rotation as R, Slerp

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(Path.home() / "data/WearGait/TransPose"))

# ── Sensor list and SMPL bone mapping ──────────────────────────────────
SENSORS = ["LowerBack", "Forehead", "Xiphoid",
           "L_Wrist", "R_Wrist",
           "L_MidLatThigh", "R_MidLatThigh",
           "L_LatShank", "R_LatShank",
           "L_Ankle", "R_Ankle",
           "L_DorsalFoot", "R_DorsalFoot"]
S = {name: i for i, name in enumerate(SENSORS)}

# SMPL joint hierarchy (parent index per joint)
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SMPL_NAMES = ["Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee",
              "Spine2", "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot",
              "Neck", "L_Collar", "R_Collar", "Head",
              "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow",
              "L_Wrist", "R_Wrist", "L_Hand", "R_Hand"]

# Mapping: SMPL joint -> sensor whose orientation drives the joint's CHILD bone
# (the bone going from this joint to the next joint down the kinematic chain).
# For joints without a dedicated sensor we either interpolate or leave at parent.
BONE_TO_SENSOR = {
    0: "LowerBack",      # Pelvis bone (the pelvis itself)
    1: "L_MidLatThigh",  # L upper leg (joint 1 -> joint 4)
    2: "R_MidLatThigh",
    3: None,             # Spine1: interpolate between LowerBack and Xiphoid
    4: "L_LatShank",     # L lower leg
    5: "R_LatShank",
    6: "Xiphoid",        # Spine2 (rough)
    7: "L_DorsalFoot",   # L foot
    8: "R_DorsalFoot",
    9: None,             # Spine3: interpolate
    10: None,            # L_Foot terminal
    11: None,            # R_Foot terminal
    12: None,            # Neck: interpolate Xiphoid <-> Forehead
    13: None,            # L_Collar
    14: None,            # R_Collar
    15: "Forehead",      # Head
    16: None,            # L_Shoulder: interpolate (per user request)
    17: None,
    18: "L_Wrist",       # L_Elbow drives forearm bone (wrist sensor is on forearm)
    19: "R_Wrist",
    20: None,
    21: None,
    22: None,
    23: None,
}

# ── ENU -> DIP ──
ENU2DIP = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float32)


def euler_to_rotmat(roll_deg, pitch_deg, yaw_deg):
    r = np.deg2rad(roll_deg); p = np.deg2rad(pitch_deg); y = np.deg2rad(yaw_deg)
    cr, sr = np.cos(r), np.sin(r); cp, sp = np.cos(p), np.sin(p); cy, sy = np.cos(y), np.sin(y)
    N = len(r)
    M = np.zeros((N, 3, 3), dtype=np.float32)
    M[:, 0, 0] = cy*cp;  M[:, 0, 1] = cy*sp*sr - sy*cr;  M[:, 0, 2] = cy*sp*cr + sy*sr
    M[:, 1, 0] = sy*cp;  M[:, 1, 1] = sy*sp*sr + cy*cr;  M[:, 1, 2] = sy*sp*cr - cy*sr
    M[:, 2, 0] = -sp;    M[:, 2, 1] = cp*sr;             M[:, 2, 2] = cp*cr
    return M


def _interp_nan_columns(arr):
    """Linear-interpolate NaN values in each column independently.

    Edge-extends through leading/trailing NaN runs (np.interp default).
    Pure-NaN columns are left untouched.
    """
    arr = np.asarray(arr, dtype=np.float64).copy()
    n = arr.shape[0]
    if n == 0:
        return arr.astype(np.float32)
    idx = np.arange(n)
    for j in range(arr.shape[1] if arr.ndim > 1 else 1):
        col = arr[:, j] if arr.ndim > 1 else arr
        mask = np.isfinite(col)
        if mask.sum() < 2:
            continue
        col_interp = np.interp(idx, idx[mask], col[mask])
        if arr.ndim > 1:
            arr[:, j] = col_interp
        else:
            arr = col_interp
    return arr.astype(np.float32)


def _yaw_aware_interp(roll, pitch, yaw):
    """Interpolate Euler angles across NaN gaps. Yaw is unwrapped to handle
    the ±180° discontinuity, interpolated, then re-wrapped to ±180°.

    Input/output are 1-D float arrays of degrees, same length, possibly NaN.
    Returns three 1-D float arrays with NaNs filled (edge-extended at ends).
    """
    roll  = np.asarray(roll,  dtype=np.float64)
    pitch = np.asarray(pitch, dtype=np.float64)
    yaw   = np.asarray(yaw,   dtype=np.float64)
    # Roll/pitch are bounded — straight linear interp.
    roll_filled  = _interp_nan_columns(roll[:, None]).ravel()
    pitch_filled = _interp_nan_columns(pitch[:, None]).ravel()
    # Yaw: only unwrap on the finite samples, interp the unwrapped values.
    finite = np.isfinite(yaw)
    if finite.sum() >= 2:
        yaw_finite = yaw[finite]
        # Unwrap in degrees (period=360)
        yaw_unwrapped = np.unwrap(np.deg2rad(yaw_finite))
        yaw_unwrapped = np.rad2deg(yaw_unwrapped)
        yaw_full = np.interp(np.arange(len(yaw)),
                             np.flatnonzero(finite),
                             yaw_unwrapped)
        # Re-wrap to (-180, 180]
        yaw_full = ((yaw_full + 180.0) % 360.0) - 180.0
    else:
        yaw_full = yaw  # leave as-is
    return roll_filled.astype(np.float32), pitch_filled.astype(np.float32), yaw_full.astype(np.float32)


def load_csv(csv_path, max_nan_fraction=0.5):
    df = pd.read_csv(csv_path)
    oris = []
    accs = []
    missing = []
    nan_frac = []  # per-sensor NaN-frame fraction (in input Euler series)
    for loc in SENSORS:
        ec = [f"{loc}_Roll", f"{loc}_Pitch", f"{loc}_Yaw"]
        ac = [f"{loc}_FreeAcc_E", f"{loc}_FreeAcc_N", f"{loc}_FreeAcc_U"]
        if not all(c in df.columns for c in ec):
            missing.append(loc)
            oris.append(None); accs.append(None)
            nan_frac.append(1.0)
            continue
        roll  = df[ec[0]].values
        pitch = df[ec[1]].values
        yaw   = df[ec[2]].values
        bad = (~np.isfinite(roll)) | (~np.isfinite(pitch)) | (~np.isfinite(yaw))
        nan_frac.append(float(bad.mean()))
        roll, pitch, yaw = _yaw_aware_interp(roll, pitch, yaw)
        M = euler_to_rotmat(roll, pitch, yaw)
        if all(c in df.columns for c in ac):
            a = df[ac].values
            a = _interp_nan_columns(a)
        else:
            a = np.zeros((len(M), 3), dtype=np.float32)
        oris.append(M); accs.append(a)
    if missing:
        raise ValueError(f"Missing sensors: {missing}")
    # Hard fail if any sensor is essentially dead (>max_nan_fraction NaN frames
    # in the raw Euler series). Otherwise, the per-sensor interpolation above
    # has already bridged the gaps.
    bad_sensors = [SENSORS[i] for i, f in enumerate(nan_frac) if f > max_nan_fraction]
    if bad_sensors:
        worst = max(zip(nan_frac, SENSORS), key=lambda t: t[0])
        raise ValueError(
            f"Sensor(s) >{max_nan_fraction:.0%} NaN: {bad_sensors} "
            f"(worst: {worst[1]} {worst[0]:.1%})")
    R_all = np.stack([ENU2DIP @ M @ ENU2DIP.T for M in oris], axis=1)
    A_all = np.stack([(ENU2DIP @ a.T).T for a in accs], axis=1)
    # Final safety check: any residual non-finite frame gets one ffill/bfill pass
    # then a fail if it persists (should be vanishingly rare after interp).
    if not np.isfinite(R_all).all():
        for arr in (R_all, A_all):
            for _ in range(2):
                m = np.isnan(arr)
                if not m.any(): break
                arr[1:][m[1:]] = arr[:-1][m[1:]]
                m = np.isnan(arr)
                if not m.any(): break
                arr[:-1][m[:-1]] = arr[1:][m[:-1]]
    if not np.isfinite(R_all).all():
        n_bad_frames = (~np.isfinite(R_all)).any(axis=(1, 2, 3)).sum()
        raise ValueError(f"NaN/Inf persists in {n_bad_frames}/{len(R_all)} frames after interp")
    return R_all, A_all


def find_still_window(R_pelvis, fps, win_s=1.0):
    """Find the earliest acceptable 1 s pelvis-still window.

    Strategy:
      1. Skip the first 1 s (startup / sensor wake-up).
      2. Try a tight criterion first: mean speed < 0.05 rad/s AND max
         instantaneous speed < 0.3 rad/s (clearly standing still).
      3. If no window passes, try a looser criterion: mean < 0.15 rad/s,
         max < 0.5 rad/s.
      4. If still none, take the window with the global minimum mean.

    Returns (start_frame_index, mean_rad_per_s, quality_tag)."""
    win = int(win_s * fps)
    rs = R.from_matrix(R_pelvis)
    delta = (rs[1:] * rs[:-1].inv()).magnitude()
    cum = np.concatenate([[0.0], np.cumsum(delta)])
    sliding_mean = (cum[win:] - cum[:len(cum)-win]) / win
    sliding_mean_rad_s = sliding_mean * fps

    from numpy.lib.stride_tricks import sliding_window_view
    if len(delta) >= win:
        windows = sliding_window_view(delta, win)
        sliding_max_rad_s = windows.max(axis=1) * fps
    else:
        sliding_max_rad_s = np.full_like(sliding_mean_rad_s, np.inf)

    skip = fps  # first 1 s
    tiers = [
        ("clean",  0.05, 0.30),
        ("loose",  0.15, 0.50),
        ("noisy",  0.30, 1.00),
    ]
    for tag, mean_t, max_t in tiers:
        valid = (sliding_mean_rad_s < mean_t) & (sliding_max_rad_s < max_t)
        valid[:skip] = False
        if valid.any():
            idx = int(np.argmax(valid))
            return idx, float(sliding_mean_rad_s[idx]), tag
    idx = int(np.argmin(sliding_mean_rad_s))
    return idx, float(sliding_mean_rad_s[idx]), "fallback"


def gravity_in_local(R_imu_at_still):
    """World gravity = (0,0,1) in DIP frame. Express in IMU local: g_local = R^T @ g_world."""
    g_world = np.array([0, 0, 1], dtype=np.float32)
    return R_imu_at_still.T @ g_world


def device2bone_from_gravity(R_imu_at_still, heading_axis_world):
    """Compute device2bone such that:
         R_bone_global = smpl2imu @ R_imu @ device2bone
       maps the bone's local +Y -> world +Y (body up) and bone's local +Z ->
       heading direction (forward) when the body is in canonical standing pose.

       At the still period, bone is identity in calibrated world. So:
           I = smpl2imu @ R_imu_still @ device2bone
       => device2bone = R_imu_still^T @ smpl2imu^T = (smpl2imu @ R_imu_still)^T

       smpl2imu rotates world axes so +Y aligns with anti-gravity and +Z aligns
       with horizontal heading. We compute smpl2imu once globally (from pelvis),
       then per-sensor device2bone makes each IMU's still output -> identity in
       the smpl-aligned frame."""
    pass  # implemented inline in main


def slerp_smooth(R_seq, fps, cutoff_hz=6.0):
    """Slerp-based low-pass: replace each frame with Slerp average over
    a window of size determined by cutoff."""
    win = max(3, int(round(fps / cutoff_hz)))
    if win % 2 == 0: win += 1
    half = win // 2
    rs = R.from_matrix(R_seq)
    quats = rs.as_quat()  # [N, 4]
    # Ensure quaternion continuity (no sign flips)
    for i in range(1, len(quats)):
        if np.dot(quats[i], quats[i-1]) < 0:
            quats[i] = -quats[i]
    out = np.zeros_like(quats)
    for i in range(len(quats)):
        lo = max(0, i - half); hi = min(len(quats), i + half + 1)
        q = quats[lo:hi].mean(axis=0)
        q = q / (np.linalg.norm(q) + 1e-9)
        out[i] = q
    return R.from_quat(out).as_matrix().astype(np.float32)


def reject_spikes(R_seq, fps, max_rad_per_s=10.0):
    """Detect frames with implausibly fast rotation; replace with Slerp from neighbors."""
    rs = R.from_matrix(R_seq)
    delta = (rs[1:] * rs[:-1].inv()).magnitude() * fps  # rad/s
    bad = np.zeros(len(R_seq), dtype=bool)
    bad[1:] = delta > max_rad_per_s
    # Bridge with Slerp from the nearest good neighbors
    if not bad.any(): return R_seq, 0
    good = ~bad
    # For each bad frame, find nearest good before and after
    out = R_seq.copy()
    quats = rs.as_quat()
    for i in np.where(bad)[0]:
        lo = i; hi = i
        while lo > 0 and bad[lo]: lo -= 1
        while hi < len(bad) - 1 and bad[hi]: hi += 1
        if good[lo] and good[hi] and hi > lo:
            t = (i - lo) / (hi - lo)
            slerp = Slerp([0, 1], R.from_quat([quats[lo], quats[hi]]))
            out[i] = slerp(t).as_matrix()
    return out, int(bad.sum())


def detect_global_flip(R_trunk_sensors, R_head_global, threshold=-0.5):
    """Use trunk sensors (LowerBack, Xiphoid) as the heading reference for
    flip detection. A trunk sensor reports 'body up' which should match the
    head's body-up direction. If the trunk's up disagrees with the head's up
    by more than 120 deg, the entire body cluster is flipped at that frame.

    Wrist/limb sensors have their own arm-swing dynamics, so we DON'T use
    them for flip detection. Once we know which frames are flipped, we apply
    the same correction to all body sensors uniformly.

    Parameters
    ----------
    R_trunk_sensors : list of [T, 3, 3] arrays (LowerBack and Xiphoid)
    R_head_global   : [T, 3, 3]

    Returns
    -------
    flipped : [T] boolean mask of frames where the body cluster is flipped
    """
    head_up = R_head_global[:, :, 1]  # [T, 3]
    cos_per_trunk = []
    for trunk in R_trunk_sensors:
        body_up = trunk[:, :, 1]
        cos_per_trunk.append(np.einsum("tk,tk->t", head_up, body_up))
    # Require agreement across trunk sensors (median below threshold)
    cos = np.median(np.stack(cos_per_trunk, axis=0), axis=0)
    flipped = cos < threshold
    return flipped


def apply_global_flip_correction(R_seq, flipped_mask):
    """Rotate flipped frames by 180 deg about world +Y."""
    Ry180 = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float32)
    out = R_seq.copy()
    if flipped_mask.any():
        out[flipped_mask] = Ry180 @ out[flipped_mask]
    return out


def slerp_pair(Ra, Rb, t=0.5):
    """Slerp between two rotation arrays at fraction t. Both [T,3,3]."""
    qa = R.from_matrix(Ra).as_quat()
    qb = R.from_matrix(Rb).as_quat()
    # ensure same hemisphere
    flip = (qa * qb).sum(axis=1) < 0
    qb[flip] = -qb[flip]
    qm = (1-t) * qa + t * qb
    qm = qm / (np.linalg.norm(qm, axis=1, keepdims=True) + 1e-9)
    return R.from_quat(qm).as_matrix().astype(np.float32)


def detect_walking_heading(csv_path, fps_native=100, walk_t0=24.0, walk_t1=49.0):
    """Detect the dominant walking direction from foot ZUPT trajectories.

    Returns (fwd_axis_dip, principal_strength_ratio, used_zupt).
    fwd_axis_dip is a 3-vector in DIP frame pointing in the user's anatomical
    forward direction (sign-disambiguated from the early-walking displacement).
    If ZUPT or trajectory PCA fails (e.g. no walking detected, missing foot
    sensors), falls back to None — caller should handle by using the legacy
    pelvis-still horizontal axis.
    """
    import pandas as pd
    from src.weargait.zupt import foot_positions_zupt
    from scipy.signal import butter, filtfilt
    try:
        df = pd.read_csv(csv_path)
        pos_L, _ = foot_positions_zupt(df, "L_DorsalFoot", fs=fps_native, frame_level=True)
        pos_R, _ = foot_positions_zupt(df, "R_DorsalFoot", fs=fps_native, frame_level=True)
    except Exception:
        return None, 0.0, False
    pelv_enu = (pos_L + pos_R) / 2
    b, a = butter(2, 0.8 / (fps_native / 2), btype="low")
    pelv_enu_lp = np.stack([filtfilt(b, a, pelv_enu[:, i]) for i in range(3)], axis=1)
    # PCA on the horizontal motion during the walking window
    s0 = int(walk_t0 * fps_native)
    s1 = min(int(walk_t1 * fps_native), pelv_enu_lp.shape[0])
    if s1 - s0 < fps_native * 5:  # need at least 5 s
        return None, 0.0, False
    horiz = pelv_enu_lp[s0:s1, :2] - pelv_enu_lp[s0:s1, :2].mean(axis=0)
    if np.linalg.norm(horiz) < 0.1:  # essentially no motion
        return None, 0.0, False
    _U, sv, Vt = np.linalg.svd(horiz, full_matrices=False)
    principal_horiz = Vt[0]  # ENU (E, N) coordinates
    strength = float(sv[0] / (sv[1] + 1e-9))
    # Sign disambiguation: the early-walk net displacement should align with +fwd
    early = pelv_enu_lp[s0 : s0 + 6 * fps_native, :2]
    if early.shape[0] >= 2:
        disp = early[-1] - early[0]
        if np.dot(disp, principal_horiz) < 0:
            principal_horiz = -principal_horiz
    # Lift to 3D in DIP frame (DIP horizontal == ENU E,N)
    fwd_dip = np.array([principal_horiz[0], principal_horiz[1], 0.0], dtype=np.float32)
    fwd_dip /= (np.linalg.norm(fwd_dip) + 1e-9)
    return fwd_dip, strength, True


def run_ik(csv, body_model, verbose=True):
    """Run the full 13-IMU IK pipeline on one CSV. Returns a dict with
    joint_pos, pose (local SMPL rotmats), tran (zeros), and diagnostic info.
    Raises on any failure (caller should catch and skip)."""
    if verbose: print(f"Loading {csv.name}...")
    R_all, A_all = load_csv(csv)
    fps_native = 100
    T = R_all.shape[0]
    if verbose: print(f"  {T} frames, {R_all.shape[1]} sensors, {fps_native} Hz")

    # ── Step 1: still window from pelvis ──
    still_idx, still_speed, still_tag = find_still_window(R_all[:, S["LowerBack"]], fps_native)
    win = int(1.0 * fps_native)
    if verbose: print(f"\nStill window: t={still_idx/fps_native:.1f}s ({still_speed:.4f} rad/s, quality={still_tag})")

    # ── Step 2: build smpl2imu ──
    # Body-up axis: anti-gravity in DIP world = (0, 0, -1). This is fixed.
    body_up_world = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    # Forward axis: detect actual walking direction from foot ZUPT (preferred).
    # Falls back to pelvis-still horizontal if ZUPT/PCA fails or motion is weak.
    fwd_world, strength, used_traj = detect_walking_heading(csv, fps_native=fps_native)
    if used_traj and strength >= 3.0:
        # Use trajectory-detected forward axis (already a unit vector in DIP)
        if verbose:
            print(f"  Heading from foot trajectory: fwd={fwd_world}  (PCA strength {strength:.1f}x)")
    else:
        # Fallback: pelvis IMU's most-horizontal local axis at the still period
        pelvis_still = R.from_matrix(R_all[still_idx:still_idx+win, S["LowerBack"]]).mean().as_matrix()
        g_local = pelvis_still.T @ np.array([0, 0, 1])
        body_up_local = -g_local / (np.linalg.norm(g_local) + 1e-9)
        horiz = np.eye(3) - np.outer(body_up_world, body_up_world)
        h_components = np.linalg.norm(horiz @ pelvis_still, axis=0)
        h_filt = h_components.copy(); h_filt[int(np.argmax(np.abs(body_up_local)))] = -1
        fwd_axis_idx = int(np.argmax(h_filt))
        fwd_world = (horiz @ pelvis_still[:, fwd_axis_idx]).astype(np.float32)
        fwd_world /= (np.linalg.norm(fwd_world) + 1e-9)
        if verbose:
            print(f"  Heading fallback (pelvis-still axis): fwd={fwd_world} (strength {strength:.1f})")

    # smpl2imu rows = (right, up, forward) in DIP coordinates
    right_world = np.cross(body_up_world, fwd_world)
    right_world = (right_world / (np.linalg.norm(right_world) + 1e-9)).astype(np.float32)
    smpl2imu = np.stack([right_world, body_up_world, fwd_world], axis=0).astype(np.float32)
    if verbose:
        print(f"  smpl2imu @ anti-gravity = {smpl2imu @ body_up_world}  (should be ~[0, 1, 0])")
        print(f"  smpl2imu @ heading       = {smpl2imu @ fwd_world}      (should be ~[0, 0, 1])")

    # ── Step 3: per-sensor device2bone ──
    # For each sensor at the still period, the bone should be at the canonical
    # "standing arms-at-side" pose:
    #   pelvis / legs / torso / head : identity (upright, facing forward)
    #   L forearm  : R_z(-90 deg)  (arm hanging down on the left side)
    #   R forearm  : R_z(+90 deg)  (arm hanging down on the right side)
    # The shoulder will absorb the upper-arm rotation (we have no upper-arm
    # sensor); when we set R_shoulder_global to this same arm-down rotation,
    # R_local_elbow at still becomes identity (= straight forearm).
    R_still = np.zeros((R_all.shape[1], 3, 3), dtype=np.float32)
    for s in range(R_all.shape[1]):
        R_still[s] = R.from_matrix(R_all[still_idx:still_idx+win, s]).mean().as_matrix()

    # Build per-sensor target rotation in calibrated SMPL world
    Rz_neg90 = R.from_rotvec([0, 0, -np.pi/2]).as_matrix().astype(np.float32)
    Rz_pos90 = R.from_rotvec([0, 0,  np.pi/2]).as_matrix().astype(np.float32)
    bone_target = {}
    for name in SENSORS:
        bone_target[name] = np.eye(3, dtype=np.float32)
    bone_target["L_Wrist"] = Rz_neg90
    bone_target["R_Wrist"] = Rz_pos90

    # device2bone[s] such that smpl2imu @ R_still[s] @ device2bone[s] = bone_target[s]
    device2bone = np.zeros_like(R_still)
    for s, name in enumerate(SENSORS):
        device2bone[s] = (smpl2imu @ R_still[s]).T @ bone_target[name]

    # ── Step 4: apply calibration ──
    R_cal = np.einsum("ab,tsbc,scd->tsad", smpl2imu, R_all, device2bone).astype(np.float32)
    if verbose:
        print(f"\nAfter calibration, pelvis 'up' axis at still: "
              f"{R_cal[still_idx + win//2, S['LowerBack'], :, 1]}")

    # ── Step 5: spike rejection per sensor ──
    n_spikes_total = 0
    for s in range(R_all.shape[1]):
        R_cal[:, s], n_sp = reject_spikes(R_cal[:, s], fps_native)
        n_spikes_total += n_sp
    if verbose: print(f"  Spikes rejected across all sensors: {n_spikes_total}")

    # ── Step 6: trunk-triggered global flip correction ──
    # Use LowerBack and Xiphoid as the trunk reference — their 'body up' should
    # match the head sensor's body up unless the body cluster has flipped.
    # Wrist/limb sensors have their own swing dynamics so they're NOT polled
    # for the trigger; the correction is applied uniformly to all body
    # sensors at the frames the trunk detects as flipped.
    head = R_cal[:, S["Forehead"]]
    trunk_sensors = [R_cal[:, S["LowerBack"]], R_cal[:, S["Xiphoid"]]]
    flipped_mask = detect_global_flip(trunk_sensors, head)
    if verbose:
        print(f"\nFlip detection (trunk vs head): {flipped_mask.sum()} frames flagged "
              f"({flipped_mask.mean():.1%} of recording)")
    if flipped_mask.any():
        for s in range(R_all.shape[1]):
            if s == S["Forehead"]:
                continue
            R_cal[:, s] = apply_global_flip_correction(R_cal[:, s], flipped_mask)

    # ── Step 7: Slerp smoothing ──
    if verbose: print(f"\nSlerp smoothing at 6 Hz cutoff...")
    for s in range(R_all.shape[1]):
        R_cal[:, s] = slerp_smooth(R_cal[:, s], fps_native, cutoff_hz=6.0)

    # ── Step 8: map sensors to bone global rotations ──
    R_bone_global = np.tile(np.eye(3, dtype=np.float32), (T, 24, 1, 1))
    for j in range(24):
        sensor_name = BONE_TO_SENSOR.get(j)
        if sensor_name is not None:
            R_bone_global[:, j] = R_cal[:, S[sensor_name]]

    # Interpolate spine joints (3, 9) between LowerBack and Xiphoid
    R_bone_global[:, 3] = slerp_pair(R_cal[:, S["LowerBack"]], R_cal[:, S["Xiphoid"]], t=0.33)
    R_bone_global[:, 9] = slerp_pair(R_cal[:, S["LowerBack"]], R_cal[:, S["Xiphoid"]], t=0.67)
    # Neck (12): between Xiphoid and Forehead
    R_bone_global[:, 12] = slerp_pair(R_cal[:, S["Xiphoid"]], R_cal[:, S["Forehead"]], t=0.5)
    # Shoulders (16, 17): no upper-arm sensor exists, so we slerp between two
    # extremes:
    #   t=0: lock to torso + arm-down rest pose (all motion absorbed by elbow)
    #   t=1: rigid-arm — shoulder = forearm sensor (no elbow motion, all at shoulder)
    # Walking arm swing is overwhelmingly at the shoulder, so t=1.0 ('rigid arm')
    # is the closest single-sensor approximation to real biomechanics. Total
    # arm motion magnitude is the same regardless of t; this only controls
    # how it's distributed between the shoulder and elbow joints.
    arm_down_L = R.from_rotvec([0, 0, -np.pi/2]).as_matrix().astype(np.float32)
    arm_down_R = R.from_rotvec([0, 0,  np.pi/2]).as_matrix().astype(np.float32)
    locked_L = R_bone_global[:, 9] @ arm_down_L
    locked_R = R_bone_global[:, 9] @ arm_down_R
    SHOULDER_SLERP_T = 0.5  # half motion at shoulder, half at elbow
    R_bone_global[:, 16] = slerp_pair(locked_L, R_cal[:, S["L_Wrist"]], SHOULDER_SLERP_T)
    R_bone_global[:, 17] = slerp_pair(locked_R, R_cal[:, S["R_Wrist"]], SHOULDER_SLERP_T)
    # Collars (13, 14): inherit from Spine3
    R_bone_global[:, 13] = R_bone_global[:, 9]
    R_bone_global[:, 14] = R_bone_global[:, 9]

    # ── Step 9: convert global to local SMPL pose ──
    R_local = np.tile(np.eye(3, dtype=np.float32), (T, 24, 1, 1))
    for j in range(24):
        p = SMPL_PARENTS[j]
        if p < 0:
            R_local[:, j] = R_bone_global[:, j]
        else:
            # R_local[j] = R_global[parent]^T @ R_global[j]
            R_local[:, j] = np.einsum("tab,tbc->tac",
                                       R_bone_global[:, p].transpose(0, 2, 1),
                                       R_bone_global[:, j])

    # ── Step 9b: detrend systematic per-joint rotation bias on hips/knees ──
    # Even after gravity calibration, the thigh and shank sensors carry small
    # residual offsets (e.g. from people standing with feet slightly out, or
    # from sensor mount tilt). These show up as a non-zero MEDIAN in the
    # walking-period local rotation, which biomechanically should average to
    # zero for symmetric gait. Subtracting the walking-period median preserves
    # gait dynamics and removes the "leg crossing" / lateral lean artifact.
    #
    # CAVEAT: This also erases inter-subject posture differences (PD patients
    # walk with characteristic flexed-knee / reduced-hip-extension means).
    # Disable via WEARGAIT_IK_NO_DETREND=1 to keep that signal for classification.
    if not os.environ.get("WEARGAIT_IK_NO_DETREND"):
        walk_lo = int(min(22 * fps_native, T - 1))
        walk_hi = int(min(walk_lo + 25 * fps_native, T))
        if walk_hi - walk_lo > 5 * fps_native:
            for j in [1, 2, 4, 5, 7, 8]:    # L/R hip, L/R knee, L/R ankle
                seg = R_local[walk_lo:walk_hi, j]
                try:
                    bias = R.from_matrix(seg).mean().as_matrix().astype(np.float32)
                except Exception:
                    continue
                # Apply inverse bias to all frames (LEFT multiply by bias.T)
                R_local[:, j] = np.einsum("ab,tbc->tac", bias.T, R_local[:, j])

    # ── Step 10: forward kinematics ──
    if verbose: print(f"\nRunning FK...")
    pose_t = torch.from_numpy(R_local).float()
    tran_t = torch.zeros(T, 3, dtype=torch.float32)
    _, joint_pos = body_model.forward_kinematics(pose_t, tran=tran_t)
    joint_pos = joint_pos.cpu().numpy()

    # ── Step 11: downsample to 60 Hz to match transpose_smpl format ──
    src_n = T; tgt_n = int(T * 60 / fps_native)
    idx = np.linspace(0, src_n - 1, tgt_n).astype(int)
    R_local_60 = R_local[idx]
    joint_pos_60 = joint_pos[idx]
    tran_60 = np.zeros((tgt_n, 3), dtype=np.float32)
    return {
        "joint_pos": joint_pos_60,
        "pose": R_local_60,
        "tran": tran_60,
        "fps": 60,
        "still_window_start": still_idx / fps_native,
        "still_window_speed": still_speed,
        "still_quality": still_tag,
        "n_spikes": n_spikes_total,
        "n_flipped": int(flipped_mask.sum()),
        "n_frames": T,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=str, default="hc100_selfpace",
                    help="CSV stem (e.g. hc100_selfpace, nls002_selfpace). "
                         "Ignored when --all is set.")
    ap.add_argument("--all", action="store_true",
                    help="Process all WearGait IMU CSVs (selfpace/hurriedpace/tug)")
    ap.add_argument("--force", action="store_true",
                    help="Re-process files even if output already exists")
    ap.add_argument("--no-render", action="store_true",
                    help="Skip rendering the comparison images")
    ap.add_argument("--out-dir", type=str, default=None,
                    help="Override the output directory (default: "
                         "~/data/WearGait/results/transpose_smpl_ik)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) \
              else Path.home() / "data/WearGait/results/transpose_smpl_ik"
    out_dir.mkdir(parents=True, exist_ok=True)

    SMPL_FILE = Path.home() / "data/WearGait/body_models/smpl/SMPL_NEUTRAL.pkl"
    import articulate as art
    body_model = art.ParametricModel(str(SMPL_FILE))

    if args.all:
        return batch_main(out_dir, body_model, force=args.force)

    csv = Path.home() / f"data/WearGait/IMU data/{args.subject}.csv"
    res = run_ik(csv, body_model, verbose=True)
    out_path = out_dir / f"{csv.stem}_ik.npz"
    np.savez_compressed(out_path, **{k: v for k, v in res.items() if isinstance(v, (np.ndarray, int, float, str))})
    print(f"\nSaved: {out_path}")
    if not args.no_render:
        render_comparison(csv.stem, res["joint_pos"], fps=60)
    return res["joint_pos"], res["pose"]


def batch_main(out_dir, body_model, force=False):
    """Process every WearGait selfpace/hurriedpace/tug CSV."""
    import re
    import time
    imu_dir = Path.home() / "data/WearGait/IMU data"
    pattern = re.compile(r"^((?:hc|nls)\d+)_(selfpace|hurriedpace|tug|selfpace_matturn)\.csv$", re.I)
    csvs = sorted([f for f in imu_dir.glob("*.csv") if pattern.match(f.name)])
    print(f"Found {len(csvs)} CSVs in {imu_dir}")

    log_path = out_dir / "_ik_batch_log.tsv"
    with open(log_path, "w") as logf:
        logf.write("file\tn_frames\tstill_t\tstill_speed\tstill_quality\tn_spikes\tn_flipped\tstatus\n")
        n_done = n_skip = n_fail = 0
        t0 = time.time()
        for i, csv in enumerate(csvs):
            stem = csv.stem
            out_path = out_dir / f"{stem}_ik.npz"
            if out_path.exists() and not force:
                n_skip += 1
                continue
            try:
                res = run_ik(csv, body_model, verbose=False)
                np.savez_compressed(out_path, **{k: v for k, v in res.items() if isinstance(v, (np.ndarray, int, float, str))})
                logf.write(f"{stem}\t{res['n_frames']}\t{res['still_window_start']:.2f}\t"
                           f"{res['still_window_speed']:.4f}\t{res['still_quality']}\t"
                           f"{res['n_spikes']}\t{res['n_flipped']}\tok\n")
                logf.flush()
                n_done += 1
            except Exception as e:
                logf.write(f"{stem}\t-\t-\t-\t-\t-\t-\tFAIL: {type(e).__name__}: {e}\n")
                logf.flush()
                n_fail += 1
            if (i + 1) % 25 == 0 or (i + 1) == len(csvs):
                elapsed = time.time() - t0
                rate = (n_done + n_fail) / elapsed if elapsed > 0 else 0
                remaining = (len(csvs) - (i + 1)) / rate if rate > 0 else 0
                print(f"  [{i+1:>3}/{len(csvs)}] done={n_done} skip={n_skip} fail={n_fail} "
                      f"({rate:.1f} files/s, ~{remaining:.0f}s remaining)")
    print(f"\nDone: {n_done} processed, {n_skip} skipped (already exist), {n_fail} failed")
    print(f"Log: {log_path}")


def render_comparison(stem, jp_ik, fps=60, suffix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    EDGES = [(0,1),(0,2),(0,3),(3,6),(6,9),(9,12),(12,15),
             (1,4),(4,7),(7,10),(2,5),(5,8),(8,11),
             (9,13),(13,16),(16,18),(18,20),(20,22),
             (9,14),(14,17),(17,19),(19,21),(21,23)]
    def ec(i, j):
        L = {1,4,7,10,13,16,18,20,22}; Rs = {2,5,8,11,14,17,19,21,23}
        if i in L or j in L: return "C0"
        if i in Rs or j in Rs: return "C3"
        return "k"

    # Load originals for comparison
    orig_dir = Path.home() / "data/WearGait/results/transpose_smpl"
    rec_dir = Path.home() / "data/WearGait/results/transpose_smpl_recal"
    p_orig = orig_dir / f"{stem}_tp.npz"
    p_rec = rec_dir / f"{stem}_tp.npz"
    jp_orig = np.load(p_orig)["joint_pos"]
    jp_rec = np.load(p_rec)["joint_pos"]

    # Center on pelvis
    def cen(jp): return jp - jp[:, 0:1]
    jp_orig = cen(jp_orig)
    jp_rec  = cen(jp_rec)
    jp_ik   = cen(jp_ik)

    # Static comparison at 5 timestamps including U-turn
    times_s = [10, 22, 27, 31, 35, 40]   # standing, walking, mid-turn, post-turn
    fig, axes = plt.subplots(3, len(times_s), figsize=(4*len(times_s), 11))
    rows = [("ORIGINAL (raw TP)", jp_orig, "C3"),
            ("v1 RECAL (post-hoc)", jp_rec, "C1"),
            ("13-IMU IK (proper)", jp_ik, "C2")]
    for ri, (lbl, jp, col) in enumerate(rows):
        for ci, t_sec in enumerate(times_s):
            f = min(int(t_sec * fps), jp.shape[0]-1)
            pts = jp[f]
            ax = axes[ri, ci]
            ax.scatter(pts[:,0], pts[:,1], c='k', s=14, zorder=3)
            for ii, jj in EDGES:
                ax.plot([pts[ii,0], pts[jj,0]], [pts[ii,1], pts[jj,1]],
                        c=ec(ii,jj), lw=1.6, zorder=2)
            ax.set_xlim(-1.0, 1.0); ax.set_ylim(-1.1, 0.9)
            ax.set_aspect('equal'); ax.grid(alpha=0.3)
            if ri == 0: ax.set_title(f"t={t_sec}s")
            if ci == 0: ax.set_ylabel(lbl, fontweight='bold', color=col)
    plt.suptitle(f"{stem}: 13-IMU direct IK vs prior pipelines", fontsize=14, y=0.99)
    out_png = Path.home() / f"data/WearGait/results/transpose_recal_compare/{stem}_ik_3way{suffix}.png"
    plt.savefig(out_png, dpi=130, bbox_inches='tight')
    print(f"Saved: {out_png}")

    # Top-down (X-Z) trajectory of pelvis/feet to check U-turn captured
    fig, ax = plt.subplots(figsize=(7, 7))
    # We removed translation, so plot heading from rotation; show foot positions only
    # Foot X-Z traces from IK (centered)
    ax.plot(jp_ik[:, 10, 0], jp_ik[:, 10, 2], "C0-", lw=0.5, label="L foot (IK)")
    ax.plot(jp_ik[:, 11, 0], jp_ik[:, 11, 2], "C3-", lw=0.5, label="R foot (IK)")
    ax.scatter([0], [0], c='k', s=30, label="pelvis (origin)")
    ax.set_xlabel("X (left-right)"); ax.set_ylabel("Z (forward)")
    ax.set_aspect('equal'); ax.grid(alpha=0.3); ax.legend()
    ax.set_title(f"{stem}: foot trace (top-down) from 13-IMU IK")
    out_png2 = Path.home() / f"data/WearGait/results/transpose_recal_compare/{stem}_ik_topdown{suffix}.png"
    plt.savefig(out_png2, dpi=130, bbox_inches='tight')
    print(f"Saved: {out_png2}")

    # Animated GIF of IK over the U-turn segment
    t0, t1 = int(25 * fps), int(38 * fps)
    step = 4  # 60 Hz -> 15 Hz
    frames = list(range(t0, t1, step))
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(-1, 1); ax.set_ylim(-1.1, 0.9)
    ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_title(f"{stem} U-turn (25-38s) — 13-IMU IK")
    pts = ax.scatter([], [], c='k', s=20, zorder=3)
    lines = []
    for ii, jj in EDGES:
        ln, = ax.plot([], [], '-', lw=1.8, c=ec(ii, jj), zorder=2)
        lines.append(ln)
    def upd(fi):
        f = frames[fi]
        p = jp_ik[f]
        pts.set_offsets(p[:, :2])
        for k, (ii, jj) in enumerate(EDGES):
            lines[k].set_data([p[ii,0], p[jj,0]], [p[ii,1], p[jj,1]])
        ax.set_xlabel(f"t={f/fps:.1f}s")
        return [pts] + lines
    anim = FuncAnimation(fig, upd, frames=len(frames), blit=False, interval=66)
    out_gif = Path.home() / f"data/WearGait/results/transpose_recal_compare/{stem}_ik_uturn{suffix}.gif"
    anim.save(out_gif, writer=PillowWriter(fps=15), dpi=100)
    print(f"Saved: {out_gif}")


if __name__ == "__main__":
    main()
