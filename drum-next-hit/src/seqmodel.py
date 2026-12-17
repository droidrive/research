"""Small causal sequence model for the next inter-event interval (#5, lane C).

Spec: research/ideas/PUSH2-2026-12-17.md section A.

Task
  For a performance with event times t[0..n-1], the target at position j
  (j >= 8, spec A: the first 8 events are never predicted) is the next
  interval d_j = t[j] - t[j-1]. The model sees only the last up-to-64 events
  t[j-64..j-1] (window), never anything from metadata (no bpm, style, ...).
  Prediction time = t[j-1] + exp(q50).

Per-event input features (event i inside the window)
  log interval to the previous event (only if that previous event is inside
  the window too), the same value relative to the window reference `ref`,
  vel_max/127, vel_sum/127, log1p(n), 9-class multi-hot, and flags.
  ref = median of the last up-to-16 log intervals in the window (a local
  tempo / time scale). The output quantiles are ref + offsets, so the network
  works in tempo-relative units.

Output
  Three quantiles (q10, q50, q90) of log(next interval in seconds); q10 <= q50
  <= q90 by construction. Point prediction = q50.
"""

import hashlib
import json
import math

import numpy as np
import torch
from torch import nn

CLASS_ORDER = ["kick", "snare", "tom_high", "tom_lowmid", "tom_floor",
               "hh_open", "hh_closed", "crash", "ride"]
_CLASS_INDEX = {c: i for i, c in enumerate(CLASS_ORDER)}
WINDOW = 64
FIRST_TARGET = 8  # spec A: events 0..7 of each performance are not predicted
REF_LAST = 16
LOG_CENTER = -2.0  # about log(0.136 s), the dev median interval
QUANTILES = (0.1, 0.5, 0.9)
# per-event raw features: [log_dt, has_dt, vel_max, vel_sum, log1p_n, 9 classes]
N_RAW = 5 + len(CLASS_ORDER)
# model input per token: raw (with log_dt centred) + relative log_dt + pad flag
N_IN = N_RAW + 2
# feature set "v2" adds per token: the next interval (relative to ref) and its
# flag, and the time from the token's event to the newest event (seconds / 2
# and in units of exp(ref) / 16). All computed from the window's own times.
N_IN_V2 = N_IN + 4
COL_ELAPSED_S = N_IN + 2


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def perf_raw_features(events):
    """(n, N_RAW) float32 array, times (n,) float64."""
    n = len(events)
    t = np.array([e["t"] for e in events], dtype=np.float64)
    x = np.zeros((n, N_RAW), dtype=np.float32)
    if n > 1:
        d = np.diff(t)
        if np.any(d <= 0):
            raise ValueError("event times must be strictly increasing")
        x[1:, 0] = np.log(d)
        x[1:, 1] = 1.0
    for i, e in enumerate(events):
        x[i, 2] = e["vel_max"] / 127.0
        x[i, 3] = e["vel_sum"] / 127.0
        x[i, 4] = math.log1p(e["n"])
        for c in e["classes"]:
            x[i, 5 + _CLASS_INDEX[c]] = 1.0
    return x, t


class Corpus:
    """Flat arrays over many performances, plus the list of target positions."""

    def __init__(self, rows):
        feats, times, starts, perf_of, targets = [], [], [], [], []
        off = 0
        self.ids, self.drummers = [], []
        for p, r in enumerate(rows):
            x, t = perf_raw_features(r["events"])
            n = len(t)
            feats.append(x)
            times.append(t)
            starts.append(np.full(n, off, dtype=np.int64))
            perf_of.append(np.full(n, p, dtype=np.int64))
            for j in range(FIRST_TARGET, n):
                targets.append(off + j)  # global index of the event to predict
            self.ids.append(r.get("id"))
            self.drummers.append(r.get("drummer"))
            off += n
        self.x = np.concatenate(feats) if feats else np.zeros((0, N_RAW), np.float32)
        self.t = np.concatenate(times) if times else np.zeros(0)
        self.start = np.concatenate(starts) if starts else np.zeros(0, np.int64)
        self.perf = np.concatenate(perf_of) if perf_of else np.zeros(0, np.int64)
        self.targets = np.array(targets, dtype=np.int64)
        # target value: log of the interval that ends at the target event
        self.y = self.x[self.targets, 0].astype(np.float32) if len(self.targets) else np.zeros(0, np.float32)

    def windows(self, tgt, feat="v1"):
        """Model inputs for targets `tgt` (global indices of the events to predict).

        Returns inp (B, WINDOW, N_IN or N_IN_V2) float32, pad (B, WINDOW) bool,
        ref (B,) float32. Window = events tgt-64 .. tgt-1 of the same
        performance, right-aligned.
        """
        tgt = np.asarray(tgt, dtype=np.int64)
        last = tgt - 1
        k = np.arange(WINDOW, dtype=np.int64) - (WINDOW - 1)
        idx = last[:, None] + k[None, :]
        first_ok = self.start[last]  # first event of the performance
        pad = idx < first_ok[:, None]
        idx = np.where(pad, last[:, None], idx)
        raw = self.x[idx]  # (B, W, N_RAW)
        raw[pad] = 0.0
        # an interval is usable only if its earlier event is inside the window
        first_in = np.argmax(~pad, axis=1)  # position of the first real event
        pos = np.arange(WINDOW)[None, :]
        has = (raw[:, :, 1] > 0) & (pos > first_in[:, None])
        raw[:, :, 1] = has.astype(np.float32)
        logdt = np.where(has, raw[:, :, 0], np.nan)
        ref = np.nanmedian(logdt[:, -REF_LAST:], axis=1)
        ref = np.where(np.isnan(ref), np.nanmedian(logdt, axis=1), ref).astype(np.float32)
        rel = np.where(has, logdt - ref[:, None], 0.0).astype(np.float32)
        raw[:, :, 0] = np.where(has, raw[:, :, 0] - LOG_CENTER, 0.0)
        parts = [raw, rel[:, :, None], pad[:, :, None].astype(np.float32)]
        if feat in ("v2", "v3"):
            nxt = np.zeros_like(rel)
            nxt[:, :-1] = rel[:, 1:]
            has_next = np.zeros_like(rel)
            has_next[:, :-1] = has[:, 1:]
            tt = self.t[idx]
            el = np.where(pad, 0.0, self.t[last] [:, None] - tt)
            el_s = np.minimum(el, 20.0) / 2.0
            el_rel = el / np.exp(ref.astype(np.float64))[:, None] / 16.0
            parts += [nxt[:, :, None], has_next[:, :, None], el_s[:, :, None].astype(np.float32),
                      np.minimum(el_rel, 16.0)[:, :, None].astype(np.float32)]
            if feat == "v3":
                parts += period_features(np.where(pad, np.nan, tt), ref)
        elif feat != "v1":
            raise ValueError(feat)
        inp = np.concatenate(parts, axis=2)
        return inp.astype(np.float32), pad, ref


# feature set "v3" = v2 + a periodicity hint computed from the window's own
# event times (no metadata): the period P is the peak of the autocorrelation of
# the window's onsets (histogram of pairwise time differences, 5 ms bins,
# Gaussian smoothing sigma 10 ms, divided by (span - lag), lags 0.15 s ..
# span/2, refined by the mean of the differences within 15 ms of the peak).
# Per token: (elapsed - P) and (elapsed - 2P) in units of exp(ref). Broadcast
# to every token: log P - ref, and the candidate next intervals
# c1 = t[a+1] + P - t_last (a = the event nearest to t_last - P, within 60 ms),
# c2 = the same two periods back, c1b = t[a+1] - t[a]; each with a flag.
N_IN_V3 = N_IN_V2 + 2 + 8
COL_C1 = N_IN_V2 + 2 + 2  # log c1 - ref (broadcast; read at the newest token)
COL_HAS_C1 = COL_C1 + 1
_PB = 0.005
_P_MIN, _P_MAX_BINS = 0.15, 1600  # lags up to 8 s


def period_features(tt, ref):
    """tt (B, W) event times (nan = pad, last column = newest event); ref (B,)."""
    B, W = tt.shape
    tl = tt[:, -1]
    span = tl - np.nanmin(tt, axis=1)
    d = tt[:, :, None] - tt[:, None, :]  # d[b, i, k] = t_i - t_k
    ok = np.isfinite(d) & (d > 0)
    lagbin = np.where(ok, np.floor(np.where(ok, d, 0) / _PB), -1).astype(np.int64)
    ok &= lagbin < _P_MAX_BINS
    rows = np.broadcast_to(np.arange(B)[:, None, None], d.shape)
    hist = np.bincount((rows[ok] * _P_MAX_BINS + lagbin[ok]), minlength=B * _P_MAX_BINS)
    hist = hist.reshape(B, _P_MAX_BINS).astype(np.float64)
    ker = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    sm_h = np.zeros_like(hist)
    for o, w in zip(range(-6, 7), ker):
        if o < 0:
            sm_h[:, :o] += w * hist[:, -o:]
        elif o > 0:
            sm_h[:, o:] += w * hist[:, :-o]
        else:
            sm_h += w * hist
    lag = (np.arange(_P_MAX_BINS) + 0.5) * _PB
    denom = np.maximum(span[:, None] - lag[None, :], 0.25)
    score = sm_h / denom
    valid = (lag[None, :] >= _P_MIN) & (lag[None, :] <= span[:, None] / 2.0)
    score = np.where(valid, score, -1.0)
    pk = score.argmax(axis=1)
    has_p = score[np.arange(B), pk] > 0
    P0 = lag[pk]
    near = ok & (np.abs(d - P0[:, None, None]) <= 0.015)
    cnt = near.sum(axis=(1, 2))
    P = np.where(cnt > 0, np.where(near, d, 0).sum(axis=(1, 2)) / np.maximum(cnt, 1), P0)
    P = np.where(has_p, P, np.nan)
    el = tl[:, None] - tt  # elapsed, nan for pads
    scale = np.exp(ref.astype(np.float64))[:, None]
    feats = []
    for m in (1, 2):
        x = (el - m * P[:, None]) / scale
        feats.append(np.clip(np.nan_to_num(x, nan=0.0), -4, 4))
    glob = []
    lp = np.log(P) - ref
    glob += [np.nan_to_num(lp, nan=0.0), np.isfinite(lp).astype(np.float64)]
    cands = []
    for m in (1, 2):
        target = m * P[:, None]
        dist = np.abs(el[:, :-1] - target)  # anchors must have a successor in the window
        dist = np.where(np.isfinite(dist), dist, np.inf)
        a = dist.argmin(axis=1)
        good = np.isfinite(P) & (dist[np.arange(B), a] <= 0.060)
        t_next = tt[np.arange(B), a + 1]
        c = t_next + m * P - tl
        c = np.where(good & np.isfinite(c), np.maximum(c, 0.020), np.nan)
        cands.append(c)
        if m == 1:
            c1b = np.where(good, t_next - tt[np.arange(B), a], np.nan)
    for c in (cands[0], cands[1], c1b):
        lc = np.log(c) - ref
        glob += [np.nan_to_num(lc, nan=0.0), np.isfinite(lc).astype(np.float64)]
    out = [f[:, :, None].astype(np.float32) for f in feats]
    out += [np.broadcast_to(g[:, None, None], (B, W, 1)).astype(np.float32) for g in glob]
    return out


class TransformerBackbone(nn.Module):
    """Encoder over the (all-past) window; readout at the newest event."""

    def __init__(self, d_model=128, n_layers=3, n_heads=4, d_ff=256, dropout=0.1, n_in=N_IN):
        super().__init__()
        self.dim = d_model
        self.inp = nn.Linear(n_in, d_model)
        self.pos = nn.Parameter(torch.zeros(WINDOW, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, inp, pad):
        h = self.inp(inp) + self.pos[None]
        h = self.enc(h, src_key_padding_mask=pad)
        return self.norm(h[:, -1])


class GRUBackbone(nn.Module):
    def __init__(self, hidden=192, n_layers=2, dropout=0.1, n_in=N_IN):
        super().__init__()
        self.dim = hidden
        self.inp = nn.Linear(n_in, hidden)
        self.gru = nn.GRU(hidden, hidden, n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, inp, pad):
        h, _ = self.gru(torch.relu(self.inp(inp)))
        return self.norm(h[:, -1])


# histogram head: bins of log(next interval) - ref
HIST_LO, HIST_HI, HIST_NB = -3.3, 3.1, 256
HIST_W = (HIST_HI - HIST_LO) / HIST_NB
HIST_CENTERS = HIST_LO + HIST_W * (np.arange(HIST_NB) + 0.5)


class IntervalModel(nn.Module):
    """backbone -> head. head 'quantile': 3 monotone quantiles (q10,q50,q90) of
    log(next interval); head 'hist': logits over HIST_NB bins of log offset
    from ref (quantiles and a mode-type point are decoded from the bins)."""

    def __init__(self, backbone, head="quantile", oref="ref"):
        super().__init__()
        self.backbone = backbone
        self.head_kind = head
        self.oref_mode = oref
        d = backbone.dim
        n_out = 3 if head == "quantile" else HIST_NB
        self.head = nn.Sequential(nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, n_out))

    def out_ref(self, inp, ref):
        """Origin of the output (log s): the window reference, or (oref 'c1', v3
        features) the periodic candidate c1 when it exists."""
        if self.oref_mode == "c1":
            return torch.where(inp[:, -1, COL_HAS_C1] > 0, ref + inp[:, -1, COL_C1], ref)
        return ref

    def forward(self, inp, pad, ref):
        """-> (output, oref). output: quantiles (B,3) log s, or hist logits
        over bins of log(next interval) - oref."""
        h = self.backbone(inp, pad)
        o = self.head(torch.cat([h, (ref - LOG_CENTER)[:, None]], dim=1))
        oref = self.out_ref(inp, ref)
        if self.head_kind == "hist":
            return o, oref
        q50 = oref + o[:, 0]
        q10 = q50 - nn.functional.softplus(o[:, 1])
        q90 = q50 + nn.functional.softplus(o[:, 2])
        return torch.stack([q10, q50, q90], dim=1), oref


def build_model(cfg):
    kind = cfg.get("arch", "transformer")
    n_in = {"v1": N_IN, "v2": N_IN_V2, "v3": N_IN_V3}[cfg.get("feat", "v1")]
    if kind == "transformer":
        bb = TransformerBackbone(cfg["d_model"], cfg["n_layers"], cfg["n_heads"],
                                 cfg["d_ff"], cfg["dropout"], n_in)
    elif kind == "gru":
        bb = GRUBackbone(cfg["hidden"], cfg["n_layers"], cfg["dropout"], n_in)
    else:
        raise ValueError(kind)
    if cfg.get("oref", "ref") == "c1" and cfg.get("feat") != "v3":
        raise ValueError("oref c1 needs feat v3")
    return IntervalModel(bb, cfg.get("head", "quantile"), cfg.get("oref", "ref"))


def hist_soft_targets(y, ref, sigma_bins=1.0):
    """Gaussian-smoothed one-hot over bins for targets y (log s)."""
    pos = (y - ref - HIST_LO) / HIST_W - 0.5
    pos = pos.clamp(0, HIST_NB - 1)
    k = torch.arange(HIST_NB, dtype=y.dtype, device=y.device)
    w = torch.exp(-0.5 * ((k[None, :] - pos[:, None]) / sigma_bins) ** 2)
    return w / w.sum(dim=1, keepdim=True)


def hist_loss(logits, y, ref, sigma_bins=1.0):
    t = hist_soft_targets(y, ref, sigma_bins)
    return -(t * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()


def hist_decode(logits, ref, box_ms=(0.0,)):
    """-> quantiles (B,3) log s, and for each half-width w (ms) a point (B,)
    log s that maximises the probability mass near it (kernel of half-width w
    in ms; w=0: the mode bin). A mode-type point suits the median absolute
    error when the next interval is multimodal (e.g. 16th vs 8th note)."""
    p = torch.softmax(logits.double(), dim=1)
    cdf = torch.cumsum(p, dim=1)
    cen = torch.as_tensor(HIST_CENTERS, dtype=torch.float64)
    qs = []
    for q in QUANTILES:
        i = torch.searchsorted(cdf, torch.full((len(p), 1), q, dtype=torch.float64)).clamp(0, HIST_NB - 1)
        c_hi = cdf.gather(1, i)[:, 0]
        c_lo = torch.where(i[:, 0] > 0, cdf.gather(1, (i - 1).clamp(min=0))[:, 0],
                           torch.zeros_like(c_hi))
        frac = ((q - c_lo) / (c_hi - c_lo).clamp(min=1e-12)).clamp(0, 1)
        # bin i covers [edge_i, edge_i + W]; linear inside the bin
        qs.append(ref.double() + HIST_LO + HIST_W * (i[:, 0].double() + frac))
    quant = torch.stack(qs, dim=1)
    points = []
    ms = torch.exp(ref.double()[:, None] + cen[None, :]) * 1000.0
    for w in box_ms:
        if w <= 0:
            j = p.argmax(dim=1)
        else:
            # sum of nested boxes (w, w/2, w/4, w/8): a stepped triangular kernel,
            # so a plateau of equal box mass is resolved toward its centre
            c0 = torch.cat([torch.zeros(len(p), 1, dtype=torch.float64), cdf], dim=1)
            score = torch.zeros_like(p)
            for m in range(4):
                wm = w / (2 ** m)
                lo = torch.searchsorted(ms, ms - wm)
                hi = torch.searchsorted(ms, ms + wm, right=True) - 1
                score = score + c0.gather(1, hi + 1) - c0.gather(1, lo)
            j = score.argmax(dim=1)
        points.append(ref.double() + cen[j])
    return quant.float(), [x.float() for x in points]


def pinball(qpred, y):
    """Mean pinball loss over the three quantiles, log space."""
    q = torch.tensor(QUANTILES, dtype=qpred.dtype, device=qpred.device)
    diff = y[:, None] - qpred
    return torch.maximum(q * diff, (q - 1) * diff).mean()


@torch.no_grad()
def predict_targets(model, corpus, tgt=None, batch=2048, device="cpu", box_ms=(0.0,), feat="v1"):
    """Quantiles (len(tgt), 3) in log seconds for the given targets; for a hist
    head also the points (len(box_ms), len(tgt)) in log seconds.
    `model` may be a list of models with the same configuration (an ensemble):
    hist heads are combined by averaging their bin probabilities."""
    models = model if isinstance(model, (list, tuple)) else [model]
    for m in models:
        m.eval()
    head = models[0].head_kind
    if tgt is None:
        tgt = corpus.targets
    out = np.zeros((len(tgt), 3), dtype=np.float32)
    pts = np.zeros((len(box_ms), len(tgt)), dtype=np.float32)
    for s in range(0, len(tgt), batch):
        inp, pad, ref = corpus.windows(tgt[s:s + batch], feat)
        ref_t = torch.from_numpy(ref).to(device)
        inp_t, pad_t = torch.from_numpy(inp).to(device), torch.from_numpy(pad).to(device)
        outs = [m(inp_t, pad_t, ref_t) for m in models]
        oref = outs[0] [1]
        if head == "hist":
            if len(models) == 1:
                logits = outs[0] [0].cpu()
            else:
                for o in outs[1:]:
                    if not torch.equal(o[1], oref):
                        raise ValueError("ensemble members disagree on the output origin")
                prob = torch.stack([torch.softmax(o[0].double(), dim=1) for o in outs]).mean(0)
                logits = torch.log(prob.clamp(min=1e-300)).cpu()
            q, ps = hist_decode(logits, oref.cpu(), box_ms)
            for b, x in enumerate(ps):
                pts[b, s:s + batch] = x.numpy()
        else:
            q = torch.stack([o[0] for o in outs]).mean(0).cpu()
            pts[:, s:s + batch] = q[:, 1].numpy()[None]
        out[s:s + batch] = q.numpy()
    return out, pts
