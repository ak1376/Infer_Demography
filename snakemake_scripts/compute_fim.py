#!/usr/bin/env python3
"""
compute_fim.py — wrapper that selects the best params and calls fisher_info_sfs

Usage (from Snakefile rule compute_fim):
  python compute_fim.py \
      --engine {wildcards.engine} \
      --fit-pkl {input.fit} \
      --sfs {input.sfs} \
      --config {params.cfg} \
      --fim-npy {output.fim} \
      --summary-json {output.summ}
"""

from __future__ import annotations
import argparse, json, pickle, importlib, importlib.util, math
from pathlib import Path
from typing import Any, List, Dict
import numpy as np

from fisher_info_sfs import observed_fim_theta

# ------------------ Model import helpers ------------------


def _load_module_func(mod_name: str, func_name: str):
    """Import a function; support `src.*` path-to-file loading."""
    if mod_name.startswith("src."):
        base = Path(__file__).parent.parent / "src"
        module_file = mod_name.replace("src.", "").replace(".", "/") + ".py"
        module_path = base / module_file
        if not module_path.exists():
            module_path = base / (mod_name.split(".")[-1] + ".py")
        spec = importlib.util.spec_from_file_location(
            mod_name.split(".")[-1], module_path
        )
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader, f"Cannot load module: {module_path}"
        spec.loader.exec_module(module)
        return getattr(module, func_name)
    return getattr(importlib.import_module(mod_name), func_name)


def _model_import_from_cfg(cfg: dict):
    """Resolve model function from config['demographic_model'] to src.simulation:*."""
    model = cfg["demographic_model"]
    if model == "drosophila_three_epoch":
        mod_path, func_name = "src.simulation", "drosophila_three_epoch"
    else:
        mod_path, func_name = "src.simulation", f"{model}_model"
    return _load_module_func(mod_path, func_name)


# ------------------ Fit-parsing helpers ------------------


def _param_order_from_cfg(cfg: dict) -> list[str]:
    # JSON preserves insertion order ⇒ use priors key order
    return list(cfg["priors"].keys())


def _fit_param_keys(fit_blob: dict) -> set:
    """Names of the parameters actually present in a fit blob (dict or list form)."""
    bp = fit_blob.get("best_params") if isinstance(fit_blob, dict) else None
    if isinstance(bp, dict):
        return set(bp.keys())
    if isinstance(bp, list) and bp and isinstance(bp[0], dict):
        return set(bp[0].keys())
    return set()


def _best_idx(fit_blob: dict) -> int | None:
    """Index of the best-ll entry for list-form fits (None for single-dict fits)."""
    bp, ll = fit_blob.get("best_params"), fit_blob.get("best_ll")
    if not isinstance(bp, list):
        return None
    if isinstance(ll, list) and len(ll) == len(bp):
        return int(np.argmax(np.array(ll, dtype=float)))
    return 0


def _theta_hat_from_fit(fit_blob: dict) -> float | None:
    """
    theta_hat saved by the REAL-data fitters (theta profiled out; see
    src/{moments,dadi}_inference_real.py), at the same entry as the best
    params. None for simulation fits, which fix theta = 4*N_ANC*mu*L.
    """
    th = fit_blob.get("theta_hat")
    if th is None:
        return None
    if isinstance(th, (list, tuple, np.ndarray)):
        th = th[_best_idx(fit_blob) or 0]
    th = float(th)
    if not np.isfinite(th) or th <= 0:
        raise ValueError(f"best fit has a non-positive/non-finite theta_hat ({th}).")
    return th


def _best_params_from_fit_any(fit_blob: dict, param_order: list[str]) -> np.ndarray:
    """
    Support both formats:
      A) {'best_params': [ {name: val}, ... ], 'best_ll': [ ... ]}
      B) {'best_params': {name: val, ...}, 'best_ll': float}
      C) (our latest wrapper) {'best_params': {name: val, ...}, 'param_order': [...], 'best_ll': float}
    Returns a vector ordered by `param_order`.
    """
    if not isinstance(fit_blob, dict):
        raise ValueError("fit-pkl must unpickle to a dict.")

    # Case C/B: single dict of params
    if isinstance(fit_blob.get("best_params"), dict):
        pd = {k: float(v) for k, v in fit_blob["best_params"].items()}
        return np.array([pd[p] for p in param_order], dtype=float)

    # Case A: list with (optional) best_ll list
    if isinstance(fit_blob.get("best_params"), list):
        params_list = fit_blob["best_params"]
        idx = _best_idx(fit_blob)
        pd = {k: float(v) for k, v in params_list[idx].items()}
        return np.array([pd[p] for p in param_order], dtype=float)

    raise ValueError("Unrecognized fit format in best_fit/fit_params.pkl.")


# ------------------ SFS helpers ------------------


def _diploid_sample_sizes_from_cfg(cfg: dict) -> Dict[str, int]:
    if "sample_sizes" in cfg and isinstance(cfg["sample_sizes"], dict):
        return {str(k): int(v) for k, v in cfg["sample_sizes"].items()}
    if "num_samples" in cfg and isinstance(cfg["num_samples"], dict):
        return {str(k): int(v) for k, v in cfg["num_samples"].items()}
    raise KeyError(
        "Config must provide 'sample_sizes' or 'num_samples' (diploid per deme)."
    )


def _fit_pts_l(sfs, cfg: dict, *, real: bool) -> List[int]:
    """
    The pts grid the dadi fit itself used, so the FIM is the curvature of the
    same extrapolated likelihood that was maximized:
      - sims: src/dadi_inference.py -> n_max_hap + pts_base (default [10, 20, 30])
      - real: src/dadi_inference_real._choose_pts_l -> cfg["pts_l"] if given,
              else n_max_hap + pts_base (default [40, 50, 60])
    n_max_hap = 2 * the largest diploid size from the SFS shape, as in both fitters.
    """
    if real and cfg.get("pts_l") is not None:
        return [int(x) for x in cfg["pts_l"]]
    pts_base = cfg.get("pts_base", [40, 50, 60] if real else [10, 20, 30])
    n_max_hap = max(2 * ((int(dim) - 1) // 2) for dim in np.shape(sfs))
    return [int(n_max_hap + int(p)) for p in pts_base]


# ------------------ CLI ------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["dadi", "moments"])
    ap.add_argument("--fit-pkl", required=True, type=Path)
    ap.add_argument("--sfs", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--fim-npy", required=True, type=Path)
    ap.add_argument("--summary-json", required=True, type=Path)
    ap.add_argument("--rel-step", type=float, default=1e-4)
    ap.add_argument(
        "--pts",
        type=str,
        default="auto",
        help='For dadi: "n1,n2,n3" or "auto" (default). Ignored for moments.',
    )
    args = ap.parse_args()

    # Load inputs
    fit_blob = pickle.load(args.fit_pkl.open("rb"))
    sfs = pickle.load(args.sfs.open("rb"))
    cfg = json.loads(args.config.read_text())
    mu = float(cfg["mutation_rate"]) * float(cfg.get("simulation_kept_fraction", 1.0))  # rate the sims used
    L = int(cfg["sequence_length"])

    # Resolve model and wrap to pass config if supported
    orig_model = _model_import_from_cfg(cfg)

    def model_func(pdict):
        try:
            return orig_model(
                pdict, cfg
            )  # our src.simulation functions accept (params, config)
        except TypeError:
            return orig_model(pdict)

    param_order = _param_order_from_cfg(cfg)
    # Restrict to parameters actually present in the fit. Config priors may list
    # non-inferred targets (e.g. bgs_target_coverage_frac) that the demographic
    # fit does not contain; the FIM is only over inferred parameters.
    fit_keys = _fit_param_keys(fit_blob)
    dropped = [p for p in param_order if p not in fit_keys]
    param_order = [p for p in param_order if p in fit_keys]
    if dropped:
        print(f"[INFO] excluding non-inferred params from FIM: {dropped}")
    theta = _best_params_from_fit_any(fit_blob, param_order)

    # Expected SFS scale: fisher_info_sfs uses 4 * N0 * mu * L (N0 = first param).
    #  - SIMS: mu (x simulation_kept_fraction) and L from the config, as the fitters.
    #  - REAL: the fit profiled theta out and saved theta_hat, defining
    #    N_ANC = theta_hat / (4 * mu * L_real) (real callable length, no kept
    #    fraction). The sim-config mu*L would instead give theta_hat *
    #    kept_fraction * (sequence_length / L_real). Pick mu so the product is
    #    exactly theta_hat at the best fit, keeping theta tied to N_ANC as in
    #    the real fit's own parameterization.
    theta_hat = _theta_hat_from_fit(fit_blob)
    real_fit = theta_hat is not None
    if real_fit:
        mu = theta_hat / (4.0 * float(theta[0]) * L)
        print(f"[INFO] real-data fit: scaling expected SFS to theta_hat={theta_hat:.6g} "
              f"at the best fit ({param_order[0]}={float(theta[0]):.6g})")

    # dadi pts
    pts = "auto"
    if args.engine == "dadi":
        if args.pts and args.pts.lower() != "auto":
            xs = [int(x) for x in args.pts.split(",")]
            if len(xs) != 3:
                raise SystemExit("--pts must be three integers or 'auto'")
            pts = xs
        else:
            pts = _fit_pts_l(sfs, cfg, real=real_fit)

    # Compute observed Fisher Information
    info, cov, se, free_idx = observed_fim_theta(
        sfs=sfs,
        param_names=param_order,
        theta_at=theta,
        model_func=model_func,
        mu=mu,
        L=L,
        engine=args.engine,
        pts=pts,
        fixed_params=None,
        rel_step=args.rel_step,
    )

    # Save outputs
    args.fim_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.fim_npy, info)

    summary = {
        "theta_at_best": float(4.0 * float(theta[0]) * mu * L),
        "theta_source": "theta_hat (profiled real-data fit)" if real_fit
                        else f"4*{param_order[0]}*mu*L",
        "dadi_pts_l": pts if args.engine == "dadi" else None,
    }
    try:
        w, _ = np.linalg.eigh(info)
        w = np.asarray(w, float)
        w_clip = np.clip(w, 1e-300, None)
        summary["logdet"] = float(np.sum(np.log(w_clip)))
        summary["min_eigen"] = float(np.min(w))
        summary["max_eigen"] = float(np.max(w))
        summary["cond"] = float(np.max(w_clip) / np.min(w_clip))
    except Exception:
        pass

    if se is not None:
        summary["SE"] = se
    diag = np.diag(info)
    summary["diag"] = {param_order[i]: float(diag[k]) for k, i in enumerate(free_idx)}

    def _sanitize(o):
        if isinstance(o, dict):
            return {k: _sanitize(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_sanitize(v) for v in o]
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None
        return o

    (args.summary_json).write_text(json.dumps(_sanitize(summary), indent=2))
    print(f"✓ FIM → {args.fim_npy}")
    print(f"✓ summary → {args.summary_json}")


if __name__ == "__main__":
    main()
