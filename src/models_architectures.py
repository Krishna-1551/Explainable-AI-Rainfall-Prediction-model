"""PyTorch neural architectures for explainable multi-station rainfall forecasting."""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from src.model import LiveWeatherRainfallTransformer


class GatedLinearUnit(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.fc = nn.Linear(d_in, d_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.fc(x).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class GatedResidualNetwork(nn.Module):
    """GRN block used in Temporal Fusion Transformer."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int | None = None, d_context: int | None = None, dropout: float = 0.1):
        super().__init__()
        d_out = d_out or d_in
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.ctx_proj = nn.Linear(d_context, d_hidden, bias=False) if d_context is not None else None
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.dropout = nn.Dropout(dropout)
        self.glu = GatedLinearUnit(d_hidden, d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        h = self.fc1(x)
        if self.ctx_proj is not None and context is not None:
            h = h + self.ctx_proj(context)
        h = F.elu(h)
        h = self.dropout(self.fc2(h))
        return self.norm(self.skip(x) + self.glu(h))


class VariableSelectionNetwork(nn.Module):
    """Computes sparse softmax weights over input covariates at every time step."""

    def __init__(self, num_vars: int, d_model: int, d_context: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.num_vars = num_vars
        self.var_projs = nn.ModuleList([nn.Linear(1, d_model) for _ in range(num_vars)])
        self.weight_grn = GatedResidualNetwork(
            d_in=num_vars * d_model,
            d_hidden=d_model,
            d_out=num_vars,
            d_context=d_context,
            dropout=dropout,
        )
        self.var_grns = nn.ModuleList(
            [GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout) for _ in range(num_vars)]
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, V)
        embs = []
        raw_concat = []
        for i in range(self.num_vars):
            vi = self.var_projs[i](x[..., i : i + 1])  # (B, T, d_model)
            raw_concat.append(vi)
            embs.append(self.var_grns[i](vi))
        flat = torch.cat(raw_concat, dim=-1)
        weights = F.softmax(self.weight_grn(flat, context=context), dim=-1)  # (B, T, V)
        stacked = torch.stack(embs, dim=-2)  # (B, T, V, d_model)
        selected = (stacked * weights.unsqueeze(-1)).sum(dim=-2)  # (B, T, d_model)
        return selected, weights


class ImprovedRainfallTransformer(nn.Module):
    """
    Improved Encoder-Decoder Transformer with:
    - Separate occurrence & conditional amount latent branches (decoupled heads)
    - Explicit cross-attention extraction for XAI visualization
    - Optional multi-scale context conditioning
    """

    def __init__(
        self,
        n_stations: int,
        history_features: int,
        future_features: int,
        history_len: int = 30,
        horizon: int = 7,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.15,
        multiscale_features: int = 0,
    ):
        super().__init__()
        self.history_len = history_len
        self.horizon = horizon
        self.d_model = d_model

        self.history_proj = nn.Sequential(
            nn.Linear(history_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.future_proj = nn.Sequential(
            nn.Linear(future_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.station_emb = nn.Embedding(n_stations, d_model)
        self.hist_pos = nn.Parameter(torch.randn(1, history_len, d_model) * 0.02)
        self.fut_pos = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)

        self.ms_proj = (
            nn.Sequential(nn.Linear(multiscale_features, d_model), nn.LayerNorm(d_model), nn.GELU())
            if multiscale_features > 0
            else None
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_model * 2, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # Separate cross-attention + FFN decoder layers so we can inspect attention weights cleanly
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

        # Decoupled occurrence & conditional amount heads
        self.occ_branch = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.amt_branch = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.last_cross_attn: torch.Tensor | None = None

    def forward(
        self,
        history: torch.Tensor,
        future: torch.Tensor,
        station_ids: torch.Tensor,
        multiscale: torch.Tensor | None = None,
        return_extras: bool = False,
    ):
        emb = self.station_emb(station_ids).unsqueeze(1)
        h_seq = self.history_proj(history) + emb + self.hist_pos
        if self.ms_proj is not None and multiscale is not None:
            ms_tok = self.ms_proj(multiscale).unsqueeze(1) + emb
            h_seq = torch.cat([ms_tok, h_seq], dim=1)
        memory = self.encoder(h_seq)

        q = self.future_proj(future) + emb + self.fut_pos
        q_norm = self.norm1(q)
        sa_out, _ = self.self_attn(q_norm, q_norm, q_norm, need_weights=False)
        q = q + sa_out

        ca_in = self.norm2(q)
        ca_out, attn_w = self.cross_attn(ca_in, memory, memory, need_weights=True, average_attn_weights=True)
        self.last_cross_attn = attn_w.detach()
        q = q + ca_out
        decoded = q + self.ffn(self.norm3(q))

        # Concatenate future-projected local signal with decoded cross-attended representation
        fut_skip = self.future_proj(future)
        fused = torch.cat([decoded, fut_skip], dim=-1)
        occ_logits = self.occ_branch(fused).squeeze(-1)
        amt_log = self.amt_branch(fused).squeeze(-1)
        if return_extras:
            return occ_logits, amt_log, {"cross_attention": attn_w}
        return occ_logits, amt_log


class TemporalFusionTransformer(nn.Module):
    """
    Temporal Fusion Transformer (Lim et al., 2021) adapted for multi-horizon rainfall:
    - Static station covariate encoders
    - Variable Selection Networks (VSN) for history & future inputs
    - Sequence-to-sequence LSTM encoder-decoder
    - Gated skip connections + Interpretable Multi-Head Self-Attention
    - Dual occurrence & conditional amount prediction heads
    """

    def __init__(
        self,
        n_stations: int,
        history_features: int,
        future_features: int,
        history_len: int = 30,
        horizon: int = 7,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.history_len = history_len
        self.horizon = horizon
        self.station_emb = nn.Embedding(n_stations, d_model)
        self.static_ctx_vsn = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        self.static_ctx_h = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        self.static_ctx_c = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        self.static_enrich = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)

        self.hist_vsn = VariableSelectionNetwork(history_features, d_model, d_context=d_model, dropout=dropout)
        self.fut_vsn = VariableSelectionNetwork(future_features, d_model, d_context=d_model, dropout=dropout)

        self.hist_lstm = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.fut_lstm = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.lstm_gate = GatedLinearUnit(d_model, d_model)
        self.lstm_norm = nn.LayerNorm(d_model)

        self.enrichment_grn = GatedResidualNetwork(d_model, d_model, d_model, d_context=d_model, dropout=dropout)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_gate = GatedLinearUnit(d_model, d_model)
        self.attn_norm = nn.LayerNorm(d_model)
        self.pos_ff_grn = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        self.out_norm = nn.LayerNorm(d_model)

        self.occ_head = nn.Linear(d_model, 1)
        self.amt_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

    def forward(self, history: torch.Tensor, future: torch.Tensor, station_ids: torch.Tensor, return_extras: bool = False):
        B = history.size(0)
        s_emb = self.station_emb(station_ids)  # (B, d_model)
        c_vsn = self.static_ctx_vsn(s_emb).unsqueeze(1)
        h0 = self.static_ctx_h(s_emb).unsqueeze(0)
        c0 = self.static_ctx_c(s_emb).unsqueeze(0)
        c_enr = self.static_enrich(s_emb).unsqueeze(1)

        h_sel, h_w = self.hist_vsn(history, context=c_vsn.expand(-1, self.history_len, -1))
        f_sel, f_w = self.fut_vsn(future, context=c_vsn.expand(-1, self.horizon, -1))

        h_lstm_out, (hn, cn) = self.hist_lstm(h_sel, (h0, c0))
        f_lstm_out, _ = self.fut_lstm(f_sel, (hn, cn))

        vsn_all = torch.cat([h_sel, f_sel], dim=1)
        lstm_all = torch.cat([h_lstm_out, f_lstm_out], dim=1)
        temporal = self.lstm_norm(vsn_all + self.lstm_gate(lstm_all))

        enriched = self.enrichment_grn(temporal, context=c_enr.expand(-1, self.history_len + self.horizon, -1))
        # Decoder queries future steps against full enriched history+future context
        fut_q = enriched[:, self.history_len :, :]
        attn_out, attn_w = self.attn(fut_q, enriched, enriched, need_weights=True, average_attn_weights=True)
        x = self.attn_norm(fut_q + self.attn_gate(attn_out))
        x = self.out_norm(fut_q + self.pos_ff_grn(x))

        occ_logits = self.occ_head(x).squeeze(-1)
        amt_log = self.amt_head(x).squeeze(-1)
        if return_extras:
            return occ_logits, amt_log, {"hist_vsn": h_w, "fut_vsn": f_w, "attention": attn_w}
        return occ_logits, amt_log


class PatchTSTForecaster(nn.Module):
    """
    PatchTST (Nie et al., 2023) adapted for multivariate exogenous future weather covariates:
    - Channel-independent patching of historical series
    - Transformer encoder across patches per variate
    - Fusion with future meteorological embeddings & station embedding
    """

    def __init__(
        self,
        n_stations: int,
        history_features: int,
        future_features: int,
        history_len: int = 30,
        horizon: int = 7,
        patch_len: int = 6,
        stride: int = 3,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.history_len = history_len
        self.horizon = horizon
        self.history_features = history_features
        self.patch_len = min(patch_len, history_len)
        self.stride = max(1, min(stride, self.patch_len))
        self.n_patches = max(1, (history_len - self.patch_len) // self.stride + 1)

        self.patch_proj = nn.Linear(self.patch_len, d_model)
        self.patch_pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_model * 2, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.patch_encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.var_pool = nn.Linear(self.n_patches * d_model, d_model)
        self.var_mix = nn.Linear(history_features * d_model, d_model)

        self.station_emb = nn.Embedding(n_stations, d_model)
        self.fut_proj = nn.Sequential(nn.Linear(future_features, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.fut_pos = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

        self.occ_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))
        self.amt_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, history: torch.Tensor, future: torch.Tensor, station_ids: torch.Tensor, return_extras: bool = False):
        B, L, C = history.shape
        # Unfold along time -> (B, C, n_patches, patch_len)
        x = history.permute(0, 2, 1).unfold(dimension=-1, size=self.patch_len, step=self.stride)
        n_p = x.size(2)
        x = x.reshape(B * C, n_p, self.patch_len)
        tok = self.patch_proj(x) + self.patch_pos[:, :n_p, :]
        enc = self.patch_encoder(tok)  # (B*C, n_p, d_model)
        var_repr = self.var_pool(enc.reshape(B, C, n_p * enc.size(-1)))  # (B, C, d_model)
        hist_global = F.gelu(self.var_mix(var_repr.reshape(B, C * enc.size(-1))))  # (B, d_model)

        emb = self.station_emb(station_ids).unsqueeze(1)
        fq = self.fut_proj(future) + emb + self.fut_pos
        ca_out, attn_w = self.cross_attn(fq, var_repr + emb, var_repr + emb, need_weights=True, average_attn_weights=True)
        dec = self.norm(fq + ca_out)
        fused = torch.cat([dec, hist_global.unsqueeze(1).expand(-1, self.horizon, -1)], dim=-1)

        occ_logits = self.occ_head(fused).squeeze(-1)
        amt_log = self.amt_head(fused).squeeze(-1)
        if return_extras:
            return occ_logits, amt_log, {"variate_attention": attn_w}
        return occ_logits, amt_log


class ITransformerForecaster(nn.Module):
    """
    iTransformer (Liu et al., 2024) adapted for multivariate rainfall forecasting:
    - Inverts time & variate dimensions so each historical variate series is a token
    - Self-attention captures inter-variable meteorological relationships
    - Future covariates cross-attend over variate tokens
    """

    def __init__(
        self,
        n_stations: int,
        history_features: int,
        future_features: int,
        history_len: int = 30,
        horizon: int = 7,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.horizon = horizon
        self.variate_embed = nn.Sequential(
            nn.Linear(history_len, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.variate_id_emb = nn.Parameter(torch.randn(1, history_features, d_model) * 0.02)
        self.station_emb = nn.Embedding(n_stations, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_model * 2, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.variate_encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.fut_proj = nn.Sequential(nn.Linear(future_features, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.fut_pos = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

        self.occ_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))
        self.amt_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, history: torch.Tensor, future: torch.Tensor, station_ids: torch.Tensor, return_extras: bool = False):
        # history: (B, L, C) -> transpose to (B, C, L)
        v_tokens = self.variate_embed(history.permute(0, 2, 1)) + self.variate_id_emb
        s_tok = self.station_emb(station_ids).unsqueeze(1)  # (B, 1, d_model)
        tokens = torch.cat([s_tok, v_tokens], dim=1)  # (B, C+1, d_model)
        var_mem = self.variate_encoder(tokens)

        fq = self.fut_proj(future) + s_tok + self.fut_pos
        ca_out, attn_w = self.cross_attn(fq, var_mem, var_mem, need_weights=True, average_attn_weights=True)
        dec = self.norm(fq + ca_out)
        fused = torch.cat([dec, var_mem[:, 0:1, :].expand(-1, self.horizon, -1)], dim=-1)

        occ_logits = self.occ_head(fused).squeeze(-1)
        amt_log = self.amt_head(fused).squeeze(-1)
        if return_extras:
            return occ_logits, amt_log, {"variate_attention": attn_w}
        return occ_logits, amt_log


class LSTMRainfallForecaster(nn.Module):
    """Deep Sequence-to-Sequence LSTM baseline with station embedding & dual heads."""

    def __init__(
        self,
        n_stations: int,
        history_features: int,
        future_features: int,
        d_model: int = 64,
        n_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.station_emb = nn.Embedding(n_stations, d_model)
        self.hist_in = nn.Linear(history_features + d_model, d_model)
        self.fut_in = nn.Linear(future_features + d_model, d_model)
        self.enc_lstm = nn.LSTM(d_model, d_model, num_layers=n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.dec_lstm = nn.LSTM(d_model, d_model, num_layers=n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(d_model)
        self.occ_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.amt_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

    def forward(self, history: torch.Tensor, future: torch.Tensor, station_ids: torch.Tensor):
        emb = self.station_emb(station_ids)
        h_emb = emb.unsqueeze(1).expand(-1, history.size(1), -1)
        f_emb = emb.unsqueeze(1).expand(-1, future.size(1), -1)
        h_in = F.gelu(self.hist_in(torch.cat([history, h_emb], dim=-1)))
        _, (hn, cn) = self.enc_lstm(h_in)
        f_in = F.gelu(self.fut_in(torch.cat([future, f_emb], dim=-1)))
        dec, _ = self.dec_lstm(f_in, (hn, cn))
        dec = self.norm(dec)
        return self.occ_head(dec).squeeze(-1), self.amt_head(dec).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
