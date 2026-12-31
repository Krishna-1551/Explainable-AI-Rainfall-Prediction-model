"""Explainable AI suite: Integrated Gradients, SHAP, LIME, and Transformer Attention."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
import torch
from lime.lime_tabular import LimeTabularExplainer


def compute_integrated_gradients(
    model: torch.nn.Module,
    hist: torch.Tensor,
    future: torch.Tensor,
    station: torch.Tensor,
    target_day: int = 0,
    steps: int = 20,
    multiscale: torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    """Compute Integrated Gradients attributions for occurrence & conditional amount."""
    model.eval()
    hb = torch.zeros_like(hist)
    fb = torch.zeros_like(future)
    total_ho = torch.zeros_like(hist)
    total_fo = torch.zeros_like(future)
    total_ha = torch.zeros_like(hist)
    total_fa = torch.zeros_like(future)

    for alpha in torch.linspace(0.0, 1.0, steps):
        h = (hb + alpha * (hist - hb)).detach().requires_grad_(True)
        f = (fb + alpha * (future - fb)).detach().requires_grad_(True)
        if multiscale is not None:
            logits, amount = model(h, f, station, multiscale=multiscale)
        else:
            logits, amount = model(h, f, station)
        goh, gof = torch.autograd.grad(logits[:, target_day].sum(), (h, f), retain_graph=True)
        gah, gaf = torch.autograd.grad(amount[:, target_day].sum(), (h, f))
        total_ho += goh.detach()
        total_fo += gof.detach()
        total_ha += gah.detach()
        total_fa += gaf.detach()

    return {
        "occ_hist": ((hist - hb) * total_ho / steps).abs().mean(dim=1).squeeze(0).numpy(),
        "occ_future": ((future - fb) * total_fo / steps).abs().mean(dim=1).squeeze(0).numpy(),
        "amt_hist": ((hist - hb) * total_ha / steps).abs().mean(dim=1).squeeze(0).numpy(),
        "amt_future": ((future - fb) * total_fa / steps).abs().mean(dim=1).squeeze(0).numpy(),
    }


def compute_transformer_ig_global(
    model: torch.nn.Module,
    H: np.ndarray,
    F: np.ndarray,
    ID: np.ndarray,
    hist_names: list[str],
    fut_names: list[str],
    max_samples: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    """Average Integrated Gradients across a representative sample of windows."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(H), size=min(max_samples, len(H)), replace=False)
    occ_h = np.zeros(len(hist_names))
    occ_f = np.zeros(len(fut_names))
    amt_h = np.zeros(len(hist_names))
    amt_f = np.zeros(len(fut_names))

    for i in idx:
        res = compute_integrated_gradients(
            model,
            torch.tensor(H[i : i + 1]),
            torch.tensor(F[i : i + 1]),
            torch.tensor(ID[i : i + 1]),
            target_day=0,
            steps=12,
        )
        occ_h += res["occ_hist"]
        occ_f += res["occ_future"]
        amt_h += res["amt_hist"]
        amt_f += res["amt_future"]

    n = float(len(idx))
    rows = []
    for name, vo, va in zip(hist_names, occ_h / n, amt_h / n):
        rows.append({"feature": f"hist_{name}", "occ_ig": float(vo), "amt_ig": float(va)})
    for name, vo, va in zip(fut_names, occ_f / n, amt_f / n):
        rows.append({"feature": f"fut_{name}", "occ_ig": float(vo), "amt_ig": float(va)})
    return pd.DataFrame(rows).sort_values("occ_ig", ascending=False)


def compute_shap_xgb_analysis(
    clf,
    reg,
    X_eval: np.ndarray,
    feature_names: list[str],
    meta_rows: pd.DataFrame,
    max_samples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Compute exact TreeSHAP values for occurrence & conditional amount across
    global test set, stations, and seasons.
    """
    rng = np.random.default_rng(seed)
    n = min(max_samples, len(X_eval))
    idx = rng.choice(len(X_eval), size=n, replace=False)
    Xs = X_eval[idx]
    ms = meta_rows.iloc[idx].reset_index(drop=True)

    expl_occ = shap.TreeExplainer(clf)
    shap_occ = expl_occ.shap_values(Xs)
    if isinstance(shap_occ, list):
        shap_occ = shap_occ[1]

    expl_amt = shap.TreeExplainer(reg)
    shap_amt = expl_amt.shap_values(Xs)

    global_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap_occ": np.abs(shap_occ).mean(axis=0),
            "mean_abs_shap_amt": np.abs(shap_amt).mean(axis=0),
        }
    ).sort_values("mean_abs_shap_occ", ascending=False)

    # Top-8 features by season and by station
    top_feats = global_df.head(8)["feature"].tolist()
    top_idx = [feature_names.index(f) for f in top_feats]

    season_rows = []
    for season, g in ms.groupby("season"):
        pos = g.index.to_numpy()
        vals = np.abs(shap_occ[pos][:, top_idx]).mean(axis=0)
        row = {"season": season, "n": int(len(pos))}
        for f, v in zip(top_feats, vals):
            row[f] = round(float(v), 4)
        season_rows.append(row)

    station_rows = []
    for st_name, g in ms.groupby("station"):
        pos = g.index.to_numpy()
        vals = np.abs(shap_occ[pos][:, top_idx]).mean(axis=0)
        row = {"station": st_name, "n": int(len(pos))}
        for f, v in zip(top_feats, vals):
            row[f] = round(float(v), 4)
        station_rows.append(row)

    return {
        "global_shap": global_df,
        "by_season_shap": pd.DataFrame(season_rows),
        "by_station_shap": pd.DataFrame(station_rows),
        "sample_shap_occ": shap_occ,
        "sample_shap_amt": shap_amt,
        "sample_idx": idx,
    }


def compute_transformer_kernel_shap(
    model: torch.nn.Module,
    H_ref: np.ndarray,
    F_ref: np.ndarray,
    ID_ref: np.ndarray,
    H_target: np.ndarray,
    F_target: np.ndarray,
    ID_target: np.ndarray,
    fut_names: list[str],
    hist_names: list[str],
    nsamples: int = 80,
) -> pd.DataFrame:
    """
    Model-agnostic KernelSHAP over aggregated history + day-1 future features
    for a target Transformer instance (perturbs channel groups relative to background).
    """
    model.eval()
    # Feature vector z in [0, 1]^(c_h + c_f): 1 = target value, 0 = background mean
    c_h = H_target.shape[-1]
    c_f = F_target.shape[-1]
    bg_h = H_ref.mean(axis=0, keepdims=True)
    bg_f = F_ref.mean(axis=0, keepdims=True)

    def predict_fn(masks: np.ndarray) -> np.ndarray:
        out_probs = []
        with torch.no_grad():
            for m in masks:
                mh = m[:c_h].reshape(1, 1, c_h)
                mf = m[c_h:].reshape(1, 1, c_f)
                h_in = torch.tensor(mh * H_target + (1.0 - mh) * bg_h, dtype=torch.float32)
                f_in = torch.tensor(mf * F_target + (1.0 - mf) * bg_f, dtype=torch.float32)
                logits, _ = model(h_in, f_in, torch.tensor(ID_target, dtype=torch.long))
                out_probs.append(float(torch.sigmoid(logits[0, 0]).item()))
        return np.asarray(out_probs, dtype=np.float32)

    expl = shap.KernelExplainer(predict_fn, np.zeros((1, c_h + c_f)))
    sv = expl.shap_values(np.ones((1, c_h + c_f)), nsamples=nsamples, silent=True)[0]
    names = [f"hist_{n}" for n in hist_names] + [f"fut_{n}" for n in fut_names]
    return pd.DataFrame({"feature": names, "shap_value": sv, "abs_shap": np.abs(sv)}).sort_values(
        "abs_shap", ascending=False
    )


def compute_lime_local_explanation(
    X_train: np.ndarray,
    X_instance: np.ndarray,
    feature_names: list[str],
    predict_proba_fn,
    num_features: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    """Run LIME local surrogate explanation for a single prediction instance."""
    explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=["No Rain", "Rain"],
        mode="classification",
        random_state=seed,
    )
    exp = explainer.explain_instance(
        data_row=X_instance,
        predict_fn=predict_proba_fn,
        num_features=num_features,
    )
    rows = [{"rule": rule, "lime_weight": float(w), "abs_weight": abs(float(w))} for rule, w in exp.as_list()]
    return pd.DataFrame(rows).sort_values("abs_weight", ascending=False)


def compute_transformer_attention_profiles(
    model: torch.nn.Module,
    H: np.ndarray,
    F: np.ndarray,
    ID: np.ndarray,
    dates: pd.DatetimeIndex,
    id_to_name: dict[int, str],
) -> dict[str, Any]:
    """
    Extract cross-attention weights from ImprovedRainfallTransformer (or iTransformer)
    and summarize temporal lag attention by season and station.
    """
    model.eval()
    with torch.no_grad():
        _, _, extras = model(
            torch.tensor(H),
            torch.tensor(F),
            torch.tensor(ID),
            return_extras=True,
        )
    if "cross_attention" in extras:
        attn = extras["cross_attention"].numpy()  # (N, horizon, history_len)
    elif "attention" in extras:
        attn = extras["attention"].numpy()
    elif "variate_attention" in extras:
        attn = extras["variate_attention"].numpy()
    else:
        return {}

    # Day-1 forecast attention over historical lag days
    day1_attn = attn[:, 0, :]  # (N, L)
    months = dates.month
    mon_mask = np.isin(months, [6, 7, 8, 9])
    non_mask = ~mon_mask

    station_profiles = {}
    for sid_int, sname in id_to_name.items():
        m = ID == sid_int
        if m.any():
            station_profiles[sname] = day1_attn[m].mean(axis=0).tolist()

    return {
        "mean_horizon_to_history": attn.mean(axis=0).tolist(),  # (horizon, L)
        "monsoon_day1_lag_profile": day1_attn[mon_mask].mean(axis=0).tolist() if mon_mask.any() else [],
        "non_monsoon_day1_lag_profile": day1_attn[non_mask].mean(axis=0).tolist() if non_mask.any() else [],
        "station_day1_lag_profiles": station_profiles,
    }
