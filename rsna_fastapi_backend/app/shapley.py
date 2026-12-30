"""Exact two-feature interventional Shapley values with an empirical background.

All four feature coalitions are evaluated; the background rows preserve their
joint distribution for the empty coalition. The caller fixes the image.
"""
import numpy as np


def explain_two_features(predict_logit, sample, background):
    sample = np.asarray(sample, dtype=np.float32).reshape(1, 2)
    background = np.asarray(background, dtype=np.float32)
    if background.ndim != 2 or background.shape[1] != 2 or not len(background):
        raise ValueError("A nonempty two-feature training background is required.")
    if not np.isfinite(background).all() or not np.isfinite(sample).all():
        raise ValueError("Explanation inputs must be finite.")
    age_only, sex_only = background.copy(), background.copy()
    age_only[:, 0] = sample[0, 0]
    sex_only[:, 1] = sample[0, 1]
    def score(values):
        result = np.asarray(predict_logit(values), dtype=float).reshape(-1)
        if len(result) != len(values) or not np.isfinite(result).all():
            raise ValueError("Invalid model logit output.")
        return result
    empty = float(score(background).mean())
    age = float(score(age_only).mean())
    sex = float(score(sex_only).mean())
    full = float(score(sample)[0])
    values = [0.5 * ((age - empty) + (full - sex)),
              0.5 * ((sex - empty) + (full - age))]
    return {"base_value": empty, "values": values, "model_logit": full,
            "additivity_error": float(abs(empty + sum(values) - full))}
