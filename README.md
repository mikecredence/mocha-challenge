# More Motion Is Not Better Motion

Code and trained models for the paper **"More Motion Is Not Better Motion:
Corpus Composition Governs Whether Augmentation Helps SMPL-Based Parkinsonian
Gait Severity Estimation"** (Caiola & Weitz, Credence). <!-- TODO: arXiv link -->

The system grades MDS-UPDRS item 3.10 (Gait) severity — an ordinal label in
{0, 1, 2, 3} — from a canonicalized SMPL motion sequence of a single walk,
with no video, appearance, or clinical metadata. It reached macro-F1 0.58 on
the hidden multi-site test set of the MoCha 2026 challenge, placing 2nd.

## How it works

```
SMPL sequence ─► 2-view projection ─► 81-frame clips ─► 3 frozen MotionAGFormer
encoders (small 26×64, large 26×128, large 26×128 seed 2) ─► per-member MLP
heads ─► softmax averaged at 0.4/0.3/0.3 ─► grade 0–3
```

Each encoder is trained only on 2D-to-3D pose lifting (Human3.6M + a
WearGait-PD-derived pool converted from inertial sensors by inverse
kinematics) and never sees severity labels; only the small MLP heads are
supervised. The paper's central finding is that *what* the lifting corpus
contains — specifically a contrast in walking speed — governs whether
augmentation helps, while corpus volume does not.

## Contents

| File | What it is |
|---|---|
| `run.py` | Inference entry point (`--input walks.pkl --output preds.json`) |
| `maf_model.py` | The three-member ensemble + MLP heads |
| `maf_featurizer.py` | SMPL → 512-d MotionAGFormer feature extractor |
| `model/` | MotionAGFormer architecture (from [TaatiTeam/MotionAGFormer](https://github.com/TaatiTeam/MotionAGFormer), Apache-2.0) |
| `assets/maf_small.pth.tr` | Encoder, 26×64, lifting-trained on H3.6M + WearGait pool |
| `assets/maf_large.pth.tr` | Encoder, 26×128 (fp16), same corpus |
| `assets/maf_larges1.pth.tr` | Encoder, 26×128, seed 2, same corpus |
| `native_head_{small,large,large_s1}.pt` | Trained MLP heads + per-member feature statistics |
| `assets/J_regressor_h36m_correct.npy` | SMPL-vertices → H3.6M-joints regressor |
| `scripts/corpus/` | Builders for each lifting pool in the paper + CARE-PD patch (see `scripts/README.md`) |
| `scripts/ik/` | WearGait-PD inertial-to-SMPL inverse-kinematics conversion |

## Setup

```bash
pip install -r requirements.txt
```

**SMPL body model (required, not redistributable):** register at
[smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de), download the neutral model,
and place it at `assets/smpl/SMPL_NEUTRAL.pkl`. We cannot ship this file —
the SMPL model is licensed by the Max Planck Institute for registered users
only.

## Usage

Input is a pickled nested dict in CARE-PD format:

```python
{subject_id: {walk_id: {
    "pose":  (T, 72) or (T, 24, 3) SMPL axis-angle pose,
    "trans": (T, 3) root translation,
    "beta":  (1, 10) shape (optional; zeros assumed),
    "fps":   float (optional; 30 assumed),
}}}
```

```bash
python run.py --input walks.pkl --output predictions.json
```

Output: `{subject_id: {walk_id: grade}}` with one grade in {0, 1, 2, 3} per
walk. CPU-only works; a GPU is used if available.

## Data

The datasets used in the paper are available from their original authors
under their own terms: [CARE-PD](https://neurips2025.care-pd.ca)
(training/evaluation), [WearGait-PD](https://doi.org/10.1038/s41597-026-06806-2)
(lifting augmentation), [BEDLAM](https://bedlam.is.tue.mpg.de) and
[GAVD](https://doi.org/10.1109/ACCESS.2025.3545787) (negative results in the
paper).

## Citation

```bibtex
@misc{caiola2026moremotion,
  title  = {More Motion Is Not Better Motion: Corpus Composition Governs
            Whether Augmentation Helps {SMPL}-Based Parkinsonian Gait
            Severity Estimation},
  author = {Caiola, Michael and Weitz, Andrew},
  year   = {2026},
  note   = {arXiv preprint}  % TODO: arXiv ID
}
```

## Acknowledgments

Built on [MotionAGFormer](https://github.com/TaatiTeam/MotionAGFormer)
(Mehraban et al., WACV 2024, Apache-2.0) and the
[CARE-PD](https://neurips2025.care-pd.ca) preprocessing conventions (Adeli et
al., NeurIPS 2025). Developed for the MoCha 2026 challenge.

## License

[Apache License 2.0](LICENSE). Code in `model/motionagformer/` derives from
the Apache-2.0 [MotionAGFormer](https://github.com/TaatiTeam/MotionAGFormer)
release. The SMPL body model is **not** included and is subject to its own
license (see Setup): free for non-commercial scientific research via
registration at MPI; commercial use requires a separate license from
[Meshcapade](https://meshcapade.com). The `smplx` package installed as a
dependency carries its own (non-commercial research) terms as well.
