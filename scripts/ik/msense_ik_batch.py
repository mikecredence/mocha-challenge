"""Batch-process all MSense MS ADLs walking trials through the 13-IMU IK.

For each subject/session, picks the longest Sway lab trial as the still-window
calibration source, then runs the IK on every MLK_Walk and TUG trial. Output
NPZ files mirror the WG ``transpose_smpl_ik/*_ik_zupt.npz`` schema (joint_pos,
pose, tran, fps) and are written under
``~/data/WearGait/results/msense_ik_batch/``.

Per-trial cost is dominated by the SMPL FK + Slerp smoothing pass (~25-30 s
on Apple silicon for a 60 s walk). With ~250 walking trials across the cohort,
the full batch takes ~2 hours. Status is logged to ``_batch_log.tsv`` so you
can resume after interruption — already-processed outputs are skipped unless
``--force`` is passed.

Usage::

    uv run scripts/msense_ik_batch.py
    uv run scripts/msense_ik_batch.py --tasks MLK_Walk           # walks only
    uv run scripts/msense_ik_batch.py --tasks MLK_Walk TUG       # both
    uv run scripts/msense_ik_batch.py --min-duration 20          # skip < 20 s
    uv run scripts/msense_ik_batch.py --force                    # reprocess
"""

from __future__ import annotations

import argparse
import inspect
import sys
import time
import traceback
import warnings
from pathlib import Path

# Match the chumpy / numpy shims from the IK script.
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

import h5py
import numpy as np
for _alias, _val in [("int", int), ("float", float), ("bool", bool),
                     ("complex", complex), ("object", object),
                     ("unicode", str), ("str", str)]:
    if not hasattr(np, _alias):
        setattr(np, _alias, _val)

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(Path.home() / "data/WearGait/TransPose"))

warnings.filterwarnings("ignore")

from src.weargait.msense_adapter import apdm_h5_to_imu13_df

DATA_ROOT = (
    Path.home()
    / "data/WearGait/msense_ms_adls/files/MS Falls Study Upload"
)
OUT_ROOT = Path.home() / "data/WearGait/results/msense_ik_batch"


# ─── Helpers ────────────────────────────────────────────────────────────


def _h5_duration_s(h5_path: Path) -> float:
    try:
        with h5py.File(h5_path, "r") as f:
            sid = next(iter(f["Sensors"].keys()))
            n = f[f"Sensors/{sid}/Accelerometer"].shape[0]
            fs = int(f[f"Sensors/{sid}/Configuration"].attrs.get("Sample Rate", 128))
            return n / fs
    except Exception:
        return 0.0


def _pick_calibration_h5(monitor_dir: Path) -> Path | None:
    """Longest Sway H5 in the directory (typically ~123 s for the standing tests)."""
    candidates = [(p, _h5_duration_s(p)) for p in monitor_dir.glob("*Sway*.h5")]
    candidates = [(p, d) for p, d in candidates if d >= 30.0]   # skip 30-s normal-standing
    if not candidates:
        return None
    return max(candidates, key=lambda t: t[1])[0]


def _list_walk_trials(monitor_dir: Path, tasks: list[str], min_duration: float) -> list[Path]:
    out = []
    for p in sorted(monitor_dir.glob("*.h5")):
        if any(task in p.name for task in tasks):
            d = _h5_duration_s(p)
            if d >= min_duration:
                out.append(p)
    return out


# ─── Single-trial IK (mirrors scripts/msense_ik_demo.py) ────────────────


def _run_one(walk_h5: Path, calib_h5: Path, body_model, out_npz: Path) -> dict:
    df_walk = apdm_h5_to_imu13_df(walk_h5, target_fs=100)
    df_cal = apdm_h5_to_imu13_df(calib_h5, target_fs=100)
    walk_offset_s = float(df_cal["Time_s"].iloc[-1]) + 1.0 / 100
    df_walk_shifted = df_walk.copy()
    df_walk_shifted["Time_s"] = df_walk_shifted["Time_s"].values + walk_offset_s
    df_combined = pd.concat([df_cal, df_walk_shifted], ignore_index=True)

    csv_combined = out_npz.with_suffix(".csv")
    csv_walkonly = out_npz.with_name(out_npz.stem + "_walkonly.csv")
    df_combined.to_csv(csv_combined, index=False)
    df_walk.to_csv(csv_walkonly, index=False)

    # Patch heading-detection window into the walk portion.
    from scripts import imu13_ik_oneshot as _ik_mod
    orig_detect = _ik_mod.detect_walking_heading
    walk_t0 = walk_offset_s + 5.0
    walk_t1 = walk_offset_s + min(30.0, len(df_walk) / 100 - 5.0)

    def _patched_detect(csv_path, fps_native=100, walk_t0=None, walk_t1=None,
                        _t0=walk_t0, _t1=walk_t1):
        return orig_detect(csv_path, fps_native=fps_native,
                            walk_t0=_t0 if walk_t0 is None else walk_t0,
                            walk_t1=_t1 if walk_t1 is None else walk_t1)

    _ik_mod.detect_walking_heading = _patched_detect
    try:
        res = _ik_mod.run_ik(csv_combined, body_model, verbose=False)
    finally:
        _ik_mod.detect_walking_heading = orig_detect

    fps = res["fps"]

    # Override pose for zero-filled-driven joints (head, neck, collars,
    # elbows, wrists, hands) so they ride rigidly with the spine instead of
    # locking at world canonical orientation (which causes the head and arms
    # to point in random world directions while the body rotates).
    import torch
    from scipy.spatial.transform import Rotation as _R
    pose_local_full = res["pose"].copy()
    follow_spine = [12, 13, 14, 15, 18, 19, 20, 21, 22, 23]
    eye3 = np.eye(3, dtype=np.float32)
    pose_local_full[:, follow_spine] = eye3
    Rz_neg90 = _R.from_rotvec([0, 0, -np.pi / 2]).as_matrix().astype(np.float32)
    Rz_pos90 = _R.from_rotvec([0, 0,  np.pi / 2]).as_matrix().astype(np.float32)
    pose_local_full[:, 16] = Rz_neg90
    pose_local_full[:, 17] = Rz_pos90
    pose_t = torch.from_numpy(pose_local_full).float()
    tran_t = torch.zeros(len(pose_local_full), 3, dtype=torch.float32)
    _, joint_pos_full = body_model.forward_kinematics(pose_t, tran=tran_t)
    joint_pos_full = joint_pos_full.cpu().numpy().astype(np.float32)
    res["pose"] = pose_local_full

    n_calib_out = int(round(walk_offset_s * fps))
    joint_pos = joint_pos_full[n_calib_out:]

    # Yaw correction so body anatomical forward (pelvis col 0) aligns with
    # walking direction.
    # Per-frame yaw correction (SMPL anatomical forward = pelvis col-2).
    pose_walk = res["pose"][n_calib_out:n_calib_out + len(joint_pos)]
    pelvis_R = pose_walk[:, 0]

    pelvis_pos_walk = joint_pos[:, 0]
    pos_centered = pelvis_pos_walk - pelvis_pos_walk.mean(axis=0)
    cov = (pos_centered.T @ pos_centered) / max(1, len(pos_centered) - 1)
    _, eigvecs = np.linalg.eigh(cov)
    walk_axis = eigvecs[:, -1]
    early = (
        pelvis_pos_walk[5 * fps:15 * fps]
        if len(pelvis_pos_walk) > 15 * fps else pelvis_pos_walk
    )
    if len(early) >= 2 and np.dot(early[-1] - early[0], walk_axis) < 0:
        walk_axis = -walk_axis
    walk_axis_h = walk_axis.copy(); walk_axis_h[1] = 0
    walk_axis_h /= np.linalg.norm(walk_axis_h) + 1e-9

    pf = pelvis_R[:, :, 2].copy()
    pf[:, 1] = 0
    pf = pf / (np.linalg.norm(pf, axis=1, keepdims=True) + 1e-9)
    cos_yaw_arr = np.clip(pf @ walk_axis_h, -1.0, 1.0)
    cross_y_arr = pf[:, 2] * walk_axis_h[0] - pf[:, 0] * walk_axis_h[2]
    yaw_walk = np.arctan2(cross_y_arr, cos_yaw_arr).astype(np.float32)

    yaw_full = np.zeros(len(joint_pos_full), dtype=np.float32)
    yaw_full[n_calib_out:n_calib_out + len(yaw_walk)] = yaw_walk
    cos_y = np.cos(yaw_full); sin_y = np.sin(yaw_full)
    Ry_full = np.zeros((len(joint_pos_full), 3, 3), dtype=np.float32)
    Ry_full[:, 0, 0] = cos_y; Ry_full[:, 0, 2] = sin_y
    Ry_full[:, 1, 1] = 1.0
    Ry_full[:, 2, 0] = -sin_y; Ry_full[:, 2, 2] = cos_y
    pelvis_full = joint_pos_full[:, 0:1, :].copy()
    joint_pos_full = (
        np.einsum("tij,tnj->tni", Ry_full, joint_pos_full - pelvis_full)
        + pelvis_full
    )
    joint_pos = joint_pos_full[n_calib_out:n_calib_out + len(yaw_walk)]
    yaw_offset = float(np.median(yaw_walk))
    yaw_applied = True

    # Pelvis trajectory from foot ZUPT (walk-only CSV).
    from scripts.imu13_walkway_postprocess import (
        _build_smpl2imu_dip, _pelvis_imu_traj_smpl,
    )
    smpl2imu = _build_smpl2imu_dip(csv_walkonly, fps_native=100)
    pelv_walk, _ = _pelvis_imu_traj_smpl(csv_walkonly, fps_native=100, fps_out=fps,
                                          smpl2imu=smpl2imu)
    n = min(len(pelv_walk), len(joint_pos))
    joint_pos = joint_pos[:n] + pelv_walk[:n, None, :]

    pose_walk_n = pose_walk[:n].astype(np.float32)
    np.savez_compressed(
        out_npz,
        joint_pos=joint_pos.astype(np.float32),
        pose=pose_walk_n,
        tran=pelv_walk[:n].astype(np.float32),
        fps=np.int64(fps),
        n_frames=np.int64(len(joint_pos)),
        yaw_offset_deg=np.float32(np.degrees(yaw_offset)),
        yaw_applied=np.bool_(yaw_applied),
        walk_offset_s=np.float32(walk_offset_s),
    )

    # Pelvis-local crossing diagnostic
    hip_vec = joint_pos[:, 1] - joint_pos[:, 2]
    hip_dir = hip_vec / (np.linalg.norm(hip_vec, axis=1, keepdims=True) + 1e-9)
    ankle_vec = joint_pos[:, 7] - joint_pos[:, 8]
    ml_local = np.einsum("tk,tk->t", ankle_vec, hip_dir)
    cross_pct = float((ml_local < 0).mean() * 100)

    # Cleanup intermediate CSVs (each ~50-200 MB) once the NPZ is written
    csv_combined.unlink(missing_ok=True)
    csv_walkonly.unlink(missing_ok=True)

    return {
        "n_frames": int(len(joint_pos)),
        "duration_s": float(len(joint_pos) / fps),
        "yaw_offset_deg": float(np.degrees(yaw_offset)),
        "yaw_applied": bool(yaw_applied),
        "still_quality": str(res["still_quality"]),
        "still_speed_rad_s": float(res["still_window_speed"]),
        "n_spikes": int(res["n_spikes"]),
        "n_flipped": int(res["n_flipped"]),
        "anatomical_cross_pct": cross_pct,
    }


# ─── Batch driver ───────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["MLK_Walk", "TUG"],
                     help="Substrings the walk-trial filename must contain")
    ap.add_argument("--min-duration", type=float, default=10.0,
                     help="Skip walking trials shorter than this (seconds)")
    ap.add_argument("--force", action="store_true",
                     help="Reprocess trials whose NPZ already exists")
    ap.add_argument("--limit", type=int, default=None,
                     help="Stop after this many trials (for testing)")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = OUT_ROOT / "_batch_log.tsv"
    SMPL_FILE = Path.home() / "data/WearGait/body_models/smpl/SMPL_NEUTRAL.pkl"
    if not SMPL_FILE.exists():
        raise FileNotFoundError(f"SMPL model missing: {SMPL_FILE}")

    import articulate as art
    body_model = art.ParametricModel(str(SMPL_FILE))

    # Enumerate (subject, session, walk_h5, calib_h5) tuples.
    plan = []
    for sdir in sorted(DATA_ROOT.glob("S*")):
        if not sdir.is_dir():
            continue
        subject = sdir.name
        for sess_dir in sorted(sdir.glob("Session_*")):
            session = sess_dir.name
            monitor_dir = sess_dir / "Lab" / "APDM" / "monitorData"
            if not monitor_dir.exists():
                continue
            calib = _pick_calibration_h5(monitor_dir)
            if calib is None:
                continue
            for walk in _list_walk_trials(monitor_dir, args.tasks, args.min_duration):
                plan.append((subject, session, walk, calib))

    if args.limit:
        plan = plan[: args.limit]
    print(f"Plan: {len(plan)} (subject, session, trial) tuples.")

    # Resume support: append-only log with header
    if not log_path.exists():
        with open(log_path, "w") as f:
            f.write(
                "subject\tsession\ttrial\tcalibration\t"
                "n_frames\tduration_s\tyaw_offset_deg\tyaw_applied\t"
                "still_quality\tstill_speed_rad_s\tn_spikes\tn_flipped\t"
                "anatomical_cross_pct\tstatus\terror\n"
            )

    n_done = n_skip = n_fail = 0
    t0 = time.time()
    for i, (subject, session, walk_h5, calib_h5) in enumerate(plan):
        out_npz = OUT_ROOT / f"{subject}_{session}_{walk_h5.stem}_ik_zupt.npz"
        if out_npz.exists() and not args.force:
            n_skip += 1
            continue
        status = "ok"
        error = ""
        info = None
        try:
            info = _run_one(walk_h5, calib_h5, body_model, out_npz)
            n_done += 1
        except Exception as e:
            status = "FAIL"
            error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            n_fail += 1

        with open(log_path, "a") as f:
            if info is not None:
                f.write(
                    f"{subject}\t{session}\t{walk_h5.name}\t{calib_h5.name}\t"
                    f"{info['n_frames']}\t{info['duration_s']:.2f}\t"
                    f"{info['yaw_offset_deg']:+.1f}\t{info['yaw_applied']}\t"
                    f"{info['still_quality']}\t{info['still_speed_rad_s']:.4f}\t"
                    f"{info['n_spikes']}\t{info['n_flipped']}\t"
                    f"{info['anatomical_cross_pct']:.2f}\t{status}\t{error}\n"
                )
            else:
                f.write(
                    f"{subject}\t{session}\t{walk_h5.name}\t{calib_h5.name}\t"
                    f"-\t-\t-\t-\t-\t-\t-\t-\t-\t{status}\t{error}\n"
                )

        elapsed = time.time() - t0
        rate = (n_done + n_fail) / elapsed if elapsed > 0 else 0
        remaining = (len(plan) - (i + 1)) / rate if rate > 0 else 0
        if (i + 1) % 5 == 0 or (i + 1) == len(plan):
            print(
                f"[{i+1:>3}/{len(plan)}] {subject}/{session}/{walk_h5.name}: "
                f"done={n_done} skip={n_skip} fail={n_fail}  "
                f"({rate:.2f}/s, ~{remaining/60:.1f} min remaining)"
            )

    print(f"\nDone: {n_done} processed, {n_skip} skipped, {n_fail} failed.")
    print(f"Outputs: {OUT_ROOT}")
    print(f"Log:     {log_path}")


if __name__ == "__main__":
    main()
