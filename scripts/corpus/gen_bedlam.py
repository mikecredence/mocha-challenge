"""Add BEDLAM2-GT walking (1636 seqs) as a lifting cohort. Run from ~/CARE-PD."""
import os, pickle, re, subprocess, joblib
P="const/const.py"; PY="./.venv/bin/python"; orig=open(P).read(); s=orig
s=re.sub(r"SUPPORTED_DATASETS = \[([^\]]*)\]", lambda m: f"SUPPORTED_DATASETS = [{m.group(1)}, 'BEDLAM2']", s, count=1)
s=s.replace("DATASET_ORIGINAL_FPS = {", "DATASET_ORIGINAL_FPS = {\n    'BEDLAM2': 30,")
s=s.replace("DATASET_FPS = {", "DATASET_FPS = {\n    'BEDLAM2': 30,")
s=s.replace("NUM_OF_PATIENTS_PER_DATASET = {", "NUM_OF_PATIENTS_PER_DATASET = {\n    'BEDLAM2': 1636,")
try:
    open(P,"w").write(s); assert "'BEDLAM2'" in open(P).read(); print("widened const",flush=True)
    bd=joblib.load("assets/datasets/BEDLAM2.pkl"); subs=sorted(bd.keys())
    eval_subs=subs[::80][:20]; train_subs=[x for x in subs if x not in eval_subs]
    fold={1:{"train":train_subs,"eval":eval_subs}}
    fp="assets/datasets/folds/Other_Datasets/BEDLAM2_fixed.pkl"; os.makedirs(os.path.dirname(fp),exist_ok=True)
    pickle.dump(fold,open(fp,"wb")); print(f"fold train={len(train_subs)} eval={len(eval_subs)}",flush=True)
    r=subprocess.run([PY,"data/preprocessing/smpl2h36m.py","-db","BEDLAM2"]); print(f"smpl2h36m rc={r.returncode}",flush=True)
finally:
    open(P,"w").write(orig); print("const restored",flush=True)
print("h36m BEDLAM2:", os.listdir("assets/datasets/h36m/BEDLAM2") if os.path.isdir("assets/datasets/h36m/BEDLAM2") else "MISSING",flush=True)
print("GEN_BEDLAM_DONE",flush=True)
