#!/usr/bin/env python3
"""Small, non-COSA-dependent research sanity checks (not a real entropy codec).

Requires numpy. Run all checks:
    python probes/sanity_probes.py all

Optional COSA feature dump:
    python probes/sanity_probes.py audit --npz /path/to/features.npz
    keys: anchor_feat [N,C], feat_mean [N,C] (optional),
          offset [N,K,3] (optional), offset_mean [N,K,3] (optional)
"""
import argparse
import json
from math import factorial, log2
from pathlib import Path
import numpy as np


def random_orthogonal(d, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((d, d))
    q, r = np.linalg.qr(a)
    # sign normalization does not change orthogonality
    q *= np.sign(np.diag(r))[None, :]
    return q


def gauge_demo(seed=0, n=128, c=32, out=24):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(n, c))
    view = rng.normal(size=(n, 3))
    wf = rng.normal(size=(out, c))
    wv = rng.normal(size=(out, 3))
    bias = rng.normal(size=out)
    q = random_orthogonal(c, seed + 1)
    h_old = f @ wf.T + view @ wv.T + bias
    y = f @ q.T
    wf_fold = wf @ q.T
    h_new = y @ wf_fold.T + view @ wv.T + bias
    error = float(np.max(np.abs(h_old - h_new)))
    # Deliberately non-zero quant error; real encoder quantizes residual around context-dependent mu.
    step = 0.27
    yq = np.round(y / step) * step
    h_quant = yq @ wf_fold.T + view @ wv.T + bias
    quant_rmse = float(np.sqrt(np.mean((h_old - h_quant)**2)))
    return {"float_prequant_max_abs_error": error, "postquant_rmse": quant_rmse,
            "Q_orth_error": float(np.max(np.abs(q.T @ q - np.eye(c))))}


def continuous_gaussian_tc(x):
    """Idealized continuous Gaussian total-correlation proxy in bits/sample.

    Note: no claim about achievable real bitrate, dimensional units or actual discretized entropy.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 2:
        raise ValueError("Expected [N,C] with N>=3,C>=2")
    sig = np.cov(arr, rowvar=False)
    # shrinkage for numerical stability; distinguish from actual covariance
    sig = 0.999 * sig + 0.001 * np.eye(sig.shape[0]) * max(np.trace(sig) / len(sig), 1e-9)
    sign, ldet = np.linalg.slogdet(sig)
    if sign <= 0:
        raise ArithmeticError("Covariance not positive definite")
    tc = 0.5 * (np.log(np.diag(sig)).sum() - ldet) / np.log(2)
    eig = np.linalg.eigvalsh(sig)
    return {"idealized_gaussian_TC_bits_per_vector": float(tc),
            "condition_number": float(eig.max() / eig.min()),
            "n": int(arr.shape[0]), "channels": int(arr.shape[1])}


def prototype_mdl_check(dictionary_bytes=2048, savings_bytes_per_use=200, n_uses=11,
                        assignment_overhead_bytes_per_use=0):
    net = n_uses * (savings_bytes_per_use - assignment_overhead_bytes_per_use) - dictionary_bytes
    # strict threshold n*(saving - assignment)>dict cost
    marginal = savings_bytes_per_use - assignment_overhead_bytes_per_use
    min_uses = int(np.floor(dictionary_bytes / marginal) + 1) if marginal > 0 else None
    return {"n_uses": n_uses, "net_saving_bytes": net, "strict_min_uses_for_gain": min_uses,
            "profitable": bool(net > 0)}


def permutation_demo(seed=0, n=10, k=6, c=8, attr_dim=3):
    """A per-offset Pointwise decoder commutes with permutation.

    This is a set-equivalence smoke test, not proof that original COSA slots may be reordered.
    """
    rng = np.random.default_rng(seed)
    offsets = rng.normal(size=(n, k, 3))
    h = rng.normal(size=(n, c))
    wo = rng.normal(size=(3, attr_dim))
    wh = rng.normal(size=(c, attr_dim))
    pred = np.tanh(offsets @ wo + (h @ wh)[:, None, :])
    p = rng.permutation(k)
    pred_perm = np.tanh(offsets[:, p, :] @ wo + (h @ wh)[:, None, :])
    # Old slot-specific head: values do not follow offset ordering unless heads are permuted too.
    slot_w = rng.normal(size=(k, attr_dim))
    wrong = np.tanh(offsets[:, p, :] @ wo + slot_w[None, :, :])
    correct = np.tanh(offsets[:, p, :] @ wo + slot_w[None, p, :])
    return {"pointwise_equivariance_max_abs": float(np.max(np.abs(pred_perm - pred[:, p, :]))),
            "naive_old_slot_error_max_abs": float(np.max(np.abs(wrong - correct))),
            "log2_k_factorial_bits_not_guaranteed_saving": float(log2(factorial(k)))}


def audit_dump(npz_path):
    data = np.load(npz_path, allow_pickle=False)
    if "anchor_feat" not in data:
        raise ValueError("anchor_feat required")
    x = data["anchor_feat"]
    m = data["feat_mean"] if "feat_mean" in data else np.zeros_like(x)
    if x.shape != m.shape:
        raise ValueError("Feature and mean shapes differ")
    out = {"feature_residual": continuous_gaussian_tc(x - m),
           "notes": "Proxies only. Use actual COSA entropy coder + full bitstream for claims."}
    if "offset" in data:
        offset = data["offset"]
        mu = data["offset_mean"] if "offset_mean" in data else np.zeros_like(offset)
        if offset.shape != mu.shape:
            raise ValueError("Offset and mean shapes differ")
        out["offset_residual"] = continuous_gaussian_tc((offset - mu).reshape(offset.shape[0], -1))
        out["offset_shape"] = list(offset.shape)
    return out


def main():
    p = argparse.ArgumentParser(description="Synthetic logic/math sanity probes, NOT a 3DGS codec")
    p.add_argument("command", choices=["all", "orbit", "reco", "set", "audit"])
    p.add_argument("--npz", default=None, help="feature dump for audit mode")
    a = p.parse_args()
    out = {}
    if a.command in {"all", "orbit"}:
        out["orbit"] = gauge_demo()
    if a.command in {"all", "reco"}:
        out["reco"] = prototype_mdl_check()
    if a.command in {"all", "set"}:
        out["set"] = permutation_demo()
    if a.command == "audit":
        if not a.npz:
            p.error("audit requires --npz")
        out["audit"] = audit_dump(a.npz)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
