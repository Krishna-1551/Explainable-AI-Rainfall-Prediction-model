"""Reusable PyTorch training and evaluation engine for rainfall forecasting models."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.data_pipeline import WindowDataset
from src.metrics_eval import evaluate_predictions, tune_threshold_on_val


class BinaryFocalLoss(nn.Module):
    """Focal loss on logits with optional positive-class weight."""

    def __init__(self, gamma: float = 1.5, pos_weight: float = 1.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight), dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha = targets * self.pos_weight + (1.0 - targets) * 1.0
        loss = alpha * ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


def _compute_amount_loss(
    pred_log: torch.Tensor,
    target_log: torch.Tensor,
    rain_mask: torch.Tensor,
    loss_type: str = "smooth_l1",
    intensity_weighting: bool = False,
) -> torch.Tensor:
    if not rain_mask.any():
        return torch.tensor(0.0, dtype=pred_log.dtype, device=pred_log.device)
    p = pred_log[rain_mask]
    y = target_log[rain_mask]
    if loss_type == "mse":
        raw = (p - y) ** 2
    elif loss_type == "huber":
        raw = F.huber_loss(p, y, reduction="none", delta=0.8)
    else:
        raw = F.smooth_l1_loss(p, y, reduction="none")
    if intensity_weighting:
        # Upweight heavier rainfall days modestly so regression does not collapse to light-rain mean
        w = 1.0 + 0.35 * torch.clamp(y, min=0.0, max=4.5)
        raw = raw * w
    return raw.mean()


def train_pytorch_model(
    model: nn.Module,
    ds: WindowDataset,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    loss_mode: str = "bce_weighted",
    pos_weight_mode: str = "balanced",
    focal_gamma: float = 1.5,
    amount_loss_type: str = "smooth_l1",
    intensity_weighting: bool = False,
    amount_loss_weight: float = 1.0,
    tune_threshold: bool = True,
    separate_amount_finetune: bool = False,
    seed: int = 42,
    use_multiscale: bool = False,
) -> dict[str, Any]:
    """Train a PyTorch dual-head rainfall model and evaluate on Val & Test."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)

    pos_frac = float(ds.YO_train.mean())
    raw_ratio = (1.0 - pos_frac) / max(pos_frac, 1e-6)
    if pos_weight_mode == "none":
        pw = 1.0
    elif pos_weight_mode == "sqrt":
        pw = float(np.sqrt(raw_ratio))
    else:  # balanced
        pw = float(min(10.0, max(1.0, raw_ratio)))

    if loss_mode == "focal":
        occ_criterion = BinaryFocalLoss(gamma=focal_gamma, pos_weight=pw)
    else:
        occ_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32))

    tensors_tr = [
        torch.tensor(ds.H_train),
        torch.tensor(ds.F_train),
        torch.tensor(ds.ID_train),
        torch.tensor(ds.YO_train),
        torch.tensor(ds.YA_train),
    ]
    if use_multiscale and ds.MS_train is not None:
        tensors_tr.append(torch.tensor(ds.MS_train))

    loader = DataLoader(TensorDataset(*tensors_tr), batch_size=batch_size, shuffle=True, num_workers=0)

    vh = torch.tensor(ds.H_val)
    vf = torch.tensor(ds.F_val)
    vi = torch.tensor(ds.ID_val)
    vo = torch.tensor(ds.YO_val)
    va = torch.tensor(ds.YA_val)
    vms = torch.tensor(ds.MS_val) if (use_multiscale and ds.MS_val is not None) else None

    th = torch.tensor(ds.H_test)
    tf = torch.tensor(ds.F_test)
    ti = torch.tensor(ds.ID_test)
    tms = torch.tensor(ds.MS_test) if (use_multiscale and ds.MS_test is not None) else None

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_val = float("inf")
    best_state = None
    no_improve = 0
    history = []
    t0 = time.perf_counter()

    def _call(h, f, i, ms=None):
        if use_multiscale and ms is not None:
            return model(h, f, i, multiscale=ms)
        return model(h, f, i)

    for ep in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for batch in loader:
            if use_multiscale and ds.MS_train is not None:
                hb, fb, ib, ob, ab, msb = batch
            else:
                hb, fb, ib, ob, ab = batch
                msb = None
            opt.zero_grad(set_to_none=True)
            logits, amt = _call(hb, fb, ib, msb)
            lo = occ_criterion(logits, ob)
            la = _compute_amount_loss(amt, ab, ob >= 0.5, amount_loss_type, intensity_weighting)
            loss = lo + amount_loss_weight * la
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.detach()))
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vl, va_pred = _call(vh, vf, vi, vms)
            vloss = float(
                occ_criterion(vl, vo)
                + amount_loss_weight * _compute_amount_loss(va_pred, va, vo >= 0.5, amount_loss_type, intensity_weighting)
            )
        history.append({"epoch": ep, "train_loss": float(np.mean(tr_losses)), "val_loss": vloss})
        if vloss < best_val:
            best_val = vloss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Optional Stage-2: freeze occurrence & backbone, fine-tune amount head exclusively on rainy days
    if separate_amount_finetune and hasattr(model, "amt_branch"):
        for p in model.parameters():
            p.requires_grad = False
        for p in model.amt_branch.parameters():
            p.requires_grad = True
        amt_opt = torch.optim.AdamW(model.amt_branch.parameters(), lr=lr * 1.5, weight_decay=weight_decay)
        best_amt_val = float("inf")
        best_amt_state = copy.deepcopy(model.state_dict())
        for _ in range(15):
            model.train()
            for batch in loader:
                if use_multiscale and ds.MS_train is not None:
                    hb, fb, ib, ob, ab, msb = batch
                else:
                    hb, fb, ib, ob, ab = batch
                    msb = None
                mask = ob >= 0.5
                if not mask.any():
                    continue
                amt_opt.zero_grad(set_to_none=True)
                _, amt = _call(hb, fb, ib, msb)
                la = _compute_amount_loss(amt, ab, mask, amount_loss_type, intensity_weighting)
                la.backward()
                amt_opt.step()
            model.eval()
            with torch.no_grad():
                _, va_pred = _call(vh, vf, vi, vms)
                val_amt_loss = float(_compute_amount_loss(va_pred, va, vo >= 0.5, amount_loss_type, intensity_weighting))
            if val_amt_loss < best_amt_val:
                best_amt_val = val_amt_loss
                best_amt_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_amt_state)
        for p in model.parameters():
            p.requires_grad = True

    train_time_s = round(time.perf_counter() - t0, 2)
    model.eval()
    with torch.no_grad():
        val_logits, val_amt_log = _call(vh, vf, vi, vms)
        test_logits, test_amt_log = _call(th, tf, ti, tms)

    val_probs = torch.sigmoid(val_logits).numpy()
    val_cond = np.expm1(np.maximum(0.0, val_amt_log.numpy()))
    test_probs = torch.sigmoid(test_logits).numpy()
    test_cond = np.expm1(np.maximum(0.0, test_amt_log.numpy()))

    if tune_threshold:
        best_thr, sweep = tune_threshold_on_val(ds.YO_val, val_probs, metric="F1")
    else:
        best_thr, sweep = 0.5, []

    val_metrics = evaluate_predictions(ds.YMM_val, val_probs, val_cond, threshold=best_thr)
    test_metrics = evaluate_predictions(ds.YMM_test, test_probs, test_cond, threshold=best_thr)

    return {
        "train_time_s": train_time_s,
        "epochs_ran": len(history),
        "best_val_loss": float(best_val),
        "pos_weight_used": float(pw),
        "threshold": float(best_thr),
        "threshold_sweep": sweep,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_probs": val_probs,
        "val_cond_mm": val_cond,
        "test_probs": test_probs,
        "test_cond_mm": test_cond,
        "history": history,
        "state_dict": copy.deepcopy(model.state_dict()),
    }
