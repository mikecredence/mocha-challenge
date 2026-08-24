"""Add WearGaitAll (IK SMPL, 349 seqs, 120 subjects) as a 10th lifting-pretraining cohort.

Run from ~/CARE-PD with the venv. Widens const (SUPPORTED_DATASETS + the per-cohort
fps/patient dicts), writes the Other_Datasets/WearGaitAll_fixed.pkl fold (all subjects in
'train', a handful in 'eval' for MPJPE), runs smpl2h36m -db WearGaitAll to produce
assets/datasets/h36m/WearGaitAll/, then restores const (lifting loader reads dirs, not the
list; severity LODO stays 4-cohort). No shell-quoting heredocs.
"""
import os
import pickle
import re
import subprocess

import joblib

P = "const/const.py"
PY = "./.venv/bin/python"
orig = open(P).read()
s = orig

# 1) widen SUPPORTED_DATASETS to include WearGaitAll (smpl2h36m asserts db is supported)
s = re.sub(r"SUPPORTED_DATASETS = \[([^\]]*)\]",
           lambda m: f"SUPPORTED_DATASETS = [{m.group(1)}, 'WearGaitAll']", s, count=1)
# 2) per-cohort dicts smpl2h36m reads: original fps (IK=60) + target fps (30) + n patients
s = s.replace("DATASET_ORIGINAL_FPS = {", "DATASET_ORIGINAL_FPS = {\n    'WearGaitAll': 60,")
s = s.replace("DATASET_FPS = {", "DATASET_FPS = {\n    'WearGaitAll': 30,")
s = s.replace("NUM_OF_PATIENTS_PER_DATASET = {", "NUM_OF_PATIENTS_PER_DATASET = {\n    'WearGaitAll': 155,")

try:
    open(P, "w").write(s)
    assert "'WearGaitAll'" in open(P).read()
    print("widened const for WearGaitAll", flush=True)

    # 3) fold: subject ids = WearGaitAll.pkl keys; npz_key.split('__')[0] must match these
    wg = joblib.load("assets/datasets/WearGaitAll.pkl")
    subs = sorted(wg.keys())
    eval_subs = subs[::15][:8]                       # ~8 subjects for MPJPE eval
    train_subs = [x for x in subs if x not in eval_subs]
    fold = {1: {"train": train_subs, "eval": eval_subs}}
    fp = "assets/datasets/folds/Other_Datasets/WearGaitAll_fixed.pkl"
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    pickle.dump(fold, open(fp, "wb"))
    print(f"fold written: train={len(train_subs)} eval={len(eval_subs)}", flush=True)

    # 4) generate h36m lifting data for WearGaitAll (both views)
    r = subprocess.run([PY, "data/preprocessing/smpl2h36m.py", "-db", "WearGaitAll"])
    print(f"smpl2h36m returncode={r.returncode}", flush=True)
finally:
    open(P, "w").write(orig)
    print("const restored (4-cohort)", flush=True)

print("h36m WearGaitAll dir:", os.listdir("assets/datasets/h36m/WearGaitAll")
      if os.path.isdir("assets/datasets/h36m/WearGaitAll") else "MISSING", flush=True)
print("GEN_WG_DONE", flush=True)
