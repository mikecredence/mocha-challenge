"""Three-member MotionAGFormer ensemble for MDS-UPDRS 3.10 gait severity.

Members, all lifting-trained on the same WearGait-augmented corpus and
differing only in backbone size and random seed:
  * small:    MotionAGFormer 26 layers x 64 dim  ->
              assets/maf_small.pth.tr   + native_head_small.pt
  * large s1: MotionAGFormer 26 layers x 128 dim (seed 2) ->
              assets/maf_larges1.pth.tr + native_head_large_s1.pt
  * large:    MotionAGFormer 26 layers x 128 dim ->
              assets/maf_large.pth.tr   + native_head_large.pt

Per walk: SMPL -> each frozen backbone's 512-d feature -> standardize by
that member's stored training mean/sd -> member MLP head [512->256->128->4]
-> softmax; average the three softmaxes at 0.4/0.3/0.3 (small upweighted)
-> argmax. The large weights ship as fp16; the large head was trained on
features from the same fp16-then-upcast weights, so the pair is consistent.

Deps: numpy + torch + smplx (pip) + the local model/ package.
"""
import os
import sys
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


class _Head(nn.Module):
    def __init__(self, d=512, h=(256, 128)):
        super().__init__()
        layers, p = [], d
        for hh in h:
            layers += [nn.Linear(p, hh), nn.BatchNorm1d(hh), nn.ReLU(), nn.Dropout(0.5)]
            p = hh
        layers += [nn.Linear(p, 4)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _load_head(fname):
    ck = torch.load(os.path.join(ROOT, fname), map_location='cpu', weights_only=False)
    head = _Head(h=tuple(ck.get('hidden', (256, 128))))
    head.load_state_dict(ck['state_dict'])
    head.eval()
    mu = np.asarray(ck['mu'], dtype=np.float32)
    sd = np.asarray(ck['sd'], dtype=np.float32)
    return head, mu, sd


class Model:
    def __init__(self):
        # three members: (head, mu, sd)
        self.head_s, self.mu_s, self.sd_s = _load_head('native_head_small.pt')
        self.head_b, self.mu_b, self.sd_b = _load_head('native_head_large_s1.pt')
        self.head_l, self.mu_l, self.sd_l = _load_head('native_head_large.pt')
        self.default = 1
        self._feat_s = None
        self._feat_b = None
        self._feat_l = None

    def _featurizers(self):
        if self._feat_s is None:
            from maf_featurizer import MAFFeaturizer
            self._feat_s = MAFFeaturizer(n_layers=26, dim_feat=64,
                                         weights_path=os.path.join(ROOT, 'assets', 'maf_small.pth.tr'))
            self._feat_b = MAFFeaturizer(n_layers=26, dim_feat=128,
                                         weights_path=os.path.join(ROOT, 'assets', 'maf_larges1.pth.tr'))
            self._feat_l = MAFFeaturizer(n_layers=26, dim_feat=128,
                                         weights_path=os.path.join(ROOT, 'assets', 'maf_large.pth.tr'))
        return self._feat_s, self._feat_b, self._feat_l

    @staticmethod
    def _probs(head, mu, sd, rows):
        X = (np.vstack(rows) - mu[None, :]) / sd[None, :]
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        with torch.no_grad():
            logits = head(torch.from_numpy(X))
            return torch.softmax(logits, dim=1).numpy()

    def predict_all(self, data: Mapping[str, Mapping[str, Mapping[str, Any]]]):
        feat_s, feat_b, feat_l = self._featurizers()
        keys, rows_s, rows_b, rows_l, missing = [], [], [], [], []
        for sid, walks in data.items():
            for wid, sample in walks.items():
                xs = xb = xl = None
                try:
                    xs = feat_s.featurize(sample)
                    xb = feat_b.featurize(sample)
                    xl = feat_l.featurize(sample)
                except Exception as e:  # noqa: BLE001
                    print(f'WARN: featurize failed {sid}/{wid}: {e}', file=sys.stderr)
                ok = (xs is not None and xb is not None and xl is not None
                      and np.all(np.isfinite(xs)) and np.all(np.isfinite(xb))
                      and np.all(np.isfinite(xl)))
                if ok:
                    keys.append((str(sid), str(wid)))
                    rows_s.append(np.asarray(xs, dtype=np.float32))
                    rows_b.append(np.asarray(xb, dtype=np.float32))
                    rows_l.append(np.asarray(xl, dtype=np.float32))
                else:
                    missing.append((str(sid), str(wid)))

        preds: dict[str, dict[str, int]] = {}
        if rows_s:
            ps = self._probs(self.head_s, self.mu_s, self.sd_s, rows_s)
            pb = self._probs(self.head_b, self.mu_b, self.sd_b, rows_b)
            pl = self._probs(self.head_l, self.mu_l, self.sd_l, rows_l)
            yp = (0.4 * ps + 0.3 * pb + 0.3 * pl).argmax(1)  # small-heavy 3-way
            for (sid, wid), p in zip(keys, yp):
                preds.setdefault(sid, {})[wid] = int(p)
        for sid, wid in missing:
            preds.setdefault(sid, {})[wid] = self.default
        return preds
