"""Inference entry point: MDS-UPDRS 3.10 gait severity from SMPL motion.

Three frozen MotionAGFormer encoders (small 26x64 + two large 26x128, all
lifting-trained on the same WearGait-augmented corpus) featurize each walk;
per-member MLP heads produce softmax probabilities, averaged at 0.4/0.3/0.3;
argmax gives one ordinal grade in {0,1,2,3} per walk.

Input: pickle of {subject_id: {walk_id: {'pose': (T,72) or (T,24,3),
'trans': (T,3), 'beta': (1,10) optional, 'fps': float optional}}}.
Output: JSON {subject_id: {walk_id: grade}}.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Mapping

from maf_model import Model

_MODEL: Model | None = None


def get_model() -> Model:
    global _MODEL
    if _MODEL is None:
        _MODEL = Model()
    return _MODEL


def predict(data: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, dict[str, int]]:
    """predictions[subject_id][walk_id] = UPDRS gait class in {0,1,2,3} (transductive)."""
    return get_model().predict_all(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local MoCha T2M inference.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.input.open("rb") as f:
        data = pickle.load(f)
    predictions = predict(data)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(predictions, f)
    print(f"Saved predictions for {sum(len(w) for w in predictions.values())} samples.")


if __name__ == "__main__":
    main()
