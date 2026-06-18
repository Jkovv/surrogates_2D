#!/usr/bin/env python3

import os, sys, json, time, argparse, importlib.util
from pathlib import Path

import numpy as np

#  keep TF quiet, deterministic-ish 
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf


# Auto-download the PDEBench 1D diffusion-reaction file from DaRUS

# PDEBench lives in DaRUS dataset doi:10.18419/darus-2986. DaRUS exposes a
# REST API, so we can (a) list the dataset's files, (b) find the 1D
# diffusion-reaction HDF5 by name, and (c) download just that one file by its
# numeric id - no PDEBench clone, no config editing. Only requests is needed.
DARUS_BASE = "https://darus.uni-stuttgart.de"
DARUS_DOI = "doi:10.18419/darus-2986"
DIFF_REACT_HINTS = ["reacdiff", "reac-diff", "1d_diff-react", "1d_diff_react"]
# anything matching these is the wrong PDE / wrong dimensionality -> reject
EXCLUDE_HINTS = ["2d", "3d", "_cfd_", "advection", "burgers", "diff-sorp",
                 "diff_sorp", "darcy", "ns_", "navier"]


def _darus_list_files(timeout=60):
    import requests
    url = f"{DARUS_BASE}/api/datasets/:persistentId/?persistentId={DARUS_DOI}"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    files = r.json()["data"]["latestVersion"]["files"]
    out = []
    for f in files:
        df = f.get("dataFile", {})
        name = df.get("filename") or f.get("label") or ""
        fid = df.get("id")
        size = df.get("filesize", 0)
        out.append((name, fid, size))
    return out


def _darus_download_file(fid, dest: Path, timeout=600):
    import requests
    url = f"{DARUS_BASE}/api/access/datafile/{fid}"
    print(f"  downloading file id {fid} -> {dest} ...")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB
                if not chunk:
                    continue
                fh.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100.0 * done / total
                    print(f"\r    {done/1e6:7.1f} / {total/1e6:7.1f} MB ({pct:4.1f}%)",
                          end="", flush=True)
        print()
    return dest


def ensure_pdebench_file(h5_arg, want_1d=True):
    """Return a local path to the 1D diffusion-reaction HDF5.

    If --h5 points to an existing file, use it. Otherwise treat --h5 as the
    desired download destination (default below) and fetch the right file from
    DaRUS automatically by scanning the dataset's file list."""
    default_dest = Path(h5_arg) if h5_arg else Path("data/1D_diff-react_NA_NA.h5")
    if default_dest.exists():
        print(f"  using existing file: {default_dest}")
        return default_dest

    print("Auto-download from DaRUS (doi:10.18419/darus-2986)")
    try:
        files = _darus_list_files()
    except Exception as e:
        sys.exit(
            "ERROR: could not query DaRUS API to auto-download "
            f"({e}).\nIf the compute node has no internet, run this on a "
            "login node, or download 1D_diff-react_NA_NA.h5 manually from\n"
            f"  {DARUS_BASE}/dataset.xhtml?persistentId={DARUS_DOI}\n"
            "and pass it with --h5 /path/to/file.h5")

    # rank candidates: name matches a reaction-diffusion hint AND is not an
    # excluded PDE/dimensionality. The 1D ReacDiff family is what PDEBench's
    # published 1D diffusion-reaction baselines refer to.
    cand = []
    for name, fid, size in files:
        low = name.lower()
        if any(x in low for x in EXCLUDE_HINTS):
            continue  # reject 2D/3D/CFD/advection/burgers/sorption outright
        if any(h in low for h in DIFF_REACT_HINTS):
            cand.append((size, name, fid))
    if not cand:
        print("  could not auto-identify a 1D reaction-diffusion file. "
              "Files in this dataset:")
        for name, fid, size in files:
            print(f"    id={fid:>8}  {size/1e6:8.1f} MB  {name}")
        sys.exit("ERROR: pass the exact file with --h5 after picking its id "
                 "(look for ReacDiff_Nu*_Rho*.hdf5), e.g. "
                 "--h5 data/ReacDiff_Nu0.5_Rho1.0.hdf5")
    # smallest matching ReacDiff file (all variants are equivalent for an
    # implementation-correctness check; smaller = faster download/train)
    cand.sort(key=lambda c: c[0])
    size, name, fid = cand[0]
    print(f"  selected: {name}  (id={fid}, {size/1e6:.1f} MB)")
    dest = default_dest if h5_arg else Path("data") / name
    return _darus_download_file(fid, dest)


# import the DeepONet 
def load_model_module(deeponet_path: Path):
    if not deeponet_path.exists():
        sys.exit(f"ERROR: could not find DeepONet code at {deeponet_path}.\n"
                 f"Pass --deeponet /path/to/deeponet.py")
    spec = importlib.util.spec_from_file_location("deeponet_module", deeponet_path)
    mod = importlib.util.module_from_spec(spec)
    if "paths" not in sys.modules:
        import types
        shim = types.ModuleType("paths")
        shim.PREPROCESSED = Path(".")
        shim.RESULTS_MODELS = Path(".")
        sys.modules["paths"] = shim
    spec.loader.exec_module(mod)
    needed = ["DeepONet", "train_model", "predict_full",
              "calculate_metrics", "set_seed"]
    missing = [n for n in needed if not hasattr(mod, n)]
    if missing:
        sys.exit(f"ERROR: module is missing {missing}. "
                 f"Is this the right deeponet.py?")
    return mod


# PDEBench loader  (confirmed format: key 'tensor' (N,T,X), 'x-coordinate',
# 't-coordinate'; HDF5, convention [b,t,x,v])
def load_pdebench_1d(h5_path, n_traj, seed):
    import h5py
    with h5py.File(h5_path, "r") as f:
        keys = list(f.keys())
        if "tensor" not in keys:
            sys.exit(f"ERROR: expected key 'tensor' in {h5_path}, found {keys}. "
                     f"This loader targets 1D scalar PDEBench files "
                     f"(e.g. 1D_diff-react_NA_NA.h5).")
        tensor = np.array(f["tensor"], dtype=np.float32) # (N, T, X)
        x = np.array(f["x-coordinate"], dtype=np.float32) # (X,)
        # t-coordinate sometimes absent; synthesise if so
        if "t-coordinate" in keys:
            t = np.array(f["t-coordinate"], dtype=np.float32)[:tensor.shape[1]]
        else:
            t = np.linspace(0.0, 1.0, tensor.shape[1], dtype=np.float32)

    N, T, X = tensor.shape
    print(f"  PDEBench tensor: N={N} trajectories, T={T} steps, X={X} points")
    print(f"  x in [{x.min():.3f},{x.max():.3f}]  t in [{t.min():.3f},{t.max():.3f}]")
    print(f"  value range [{tensor.min():.4f},{tensor.max():.4f}]  NaN={np.isnan(tensor).any()}")

    # sub-sample a manageable family of trajectories (still a real IC family)
    rng = np.random.default_rng(seed)
    if n_traj < N:
        sel = rng.choice(N, size=n_traj, replace=False)
        tensor = tensor[sel]
        print(f"  using {n_traj} of {N} trajectories (random, seed {seed})")
    return tensor, x, t

# adapting INPUT ONLY (model stays unchanged)
def build_branch_inputs_pdebench(ic_field, lead_norm):
    """ADAPT: build_branch_inputs() reads 7 numbers from the cytokine
    field + the cell mask. PDEBench has no cells, so the SAME 7-slot vector is
    filled from the INITIAL-CONDITION FIELD itself:

        original slot                       -> PDEBench analogue
        0 max of cytokine frame             -> max of IC field        (scaled)
        1 mean of cytokine frame            -> mean of IC field       (scaled)
        2 std of cytokine frame             -> std of IC field
        3 centroid_x of CELL MASK           -> centroid_x of |IC field|
        4 centroid_y of CELL MASK           -> (1D: reuse a 2nd field moment)
        5 occupied fraction of CELL MASK    -> fraction |IC|>tol (field extent)
        6 normalised time                   -> normalised lead time

    Only the SOURCE of the numbers changes (mask -> field); the vector length,
    the [0,1] scaling style, and the role (a compact state summary fed to the
    branch) are identical to the original."""
    Ntr, X = ic_field.shape
    xs = np.linspace(0.0, 1.0, X, dtype=np.float32)
    out = np.zeros((Ntr, 7), dtype=np.float32)
    for i in range(Ntr):
        f = ic_field[i]
        a = np.abs(f)
        tot = float(a.sum()) + 1e-6
        # [0,1]-style scaling per slot, mirroring the original (which maps
        # tanh-normalised fields via (x+1)/2). PDEBench fields are ~O(1) and
        # non-negative-ish; we min-max each trajectory's IC to keep the branch
        # inputs in a comparable range without touching the model.
        fmin, fmax = float(f.min()), float(f.max())
        rng = (fmax - fmin) + 1e-6
        out[i, 0] = (fmax - fmin) / rng # =1 (kept for shape parity)
        out[i, 1] = (float(f.mean()) - fmin) / rng # mean position in range
        out[i, 2] = float(f.std()) / rng # spread 
        out[i, 3] = float(np.sum(xs * a) / tot) # |field| centroid (x)
        # ADAPT: no second spatial axis in 1D -> use a normalised second moment
        out[i, 4] = float(np.sum((xs ** 2) * a) / tot)
        out[i, 5] = float(np.mean(a > (0.05 * (fmax + 1e-6))))  # field "extent"
        out[i, 6] = float(lead_norm)  # normalised lead time
    return out


def build_trunk_inputs_pdebench(ic_field, x_coord):
    """ADAPT: build_trunk_inputs() returns (x, y) + 22 cytokine/mask
    channels = 24 numbers per point. PDEBench 1D has one coordinate and no
    masks, so each point carries (x, ic_value) = 2 numbers. The trunk MECHANISM
    (gated Hadamard layers) is unchanged; only the per-point feature vector
    width changes because the data genuinely has fewer channels."""
    Ntr, X = ic_field.shape
    xs = ((x_coord - x_coord.min()) /
          (x_coord.max() - x_coord.min() + 1e-9) * 2.0 - 1.0).astype(np.float32) # ->[-1,1]
    xs = np.broadcast_to(xs[None, :, None], (Ntr, X, 1)) # (N, X, 1)
    val = ic_field[:, :, None].astype(np.float32) # (N, X, 1)
    return np.concatenate([xs, val], axis=-1) # (N, X, 2)


def build_dataset_validation(Xbranch, Xtrunk, Yf, batch_size, chunk_size,
                             feat_dim, shuffle=True):
    """ADAPT (data I/O only, NOT the model): a copy of build_dataset
    with the trunk feature width as a parameter (feat_dim) instead of the
    hard-coded 24. The original pipeline assumes 24 features per point (2 coords +
    22 cytokine/mask channels); PDEBench 1D has feat_dim=2 (x, ic_value), so the
    hard-coded 24 would reject our input at the tf.data signature check.

    Everything else - the chunking, the (xb, xt, sz)->y layout, the zero
    padding of the final short chunk, the masked-MSE-compatible size tensor -
    is byte-for-byte the original mechanism. The model, training loop, prediction,
    and prediction are still imported unchanged from all.py; only this
    feeder is localised because it bakes in a dataset-specific constant."""
    import tensorflow as tf
    N, n_pts, _ = Xtrunk.shape
    chunks = list(range(0, n_pts, chunk_size))

    def gen():
        order = np.arange(N)
        if shuffle:
            np.random.shuffle(order)
        for i in order:
            xb = Xbranch[i]
            for s in chunks:
                e = min(s + chunk_size, n_pts)
                size = e - s
                xt = Xtrunk[i, s:e]
                y = Yf[i, s:e]
                if size < chunk_size:
                    pad = chunk_size - size
                    # ADAPT: pad to feat_dim wide (all.py hard-codes 24 here)
                    xt = np.concatenate(
                        [xt, np.zeros((pad, feat_dim), np.float32)], axis=0)
                    y = np.concatenate([y, np.zeros((pad, 1), np.float32)], axis=0)
                sz = np.array([size], dtype=np.int32)
                yield (xb, xt, sz), y

    sig = (
        (tf.TensorSpec((7,), tf.float32),
         tf.TensorSpec((chunk_size, feat_dim), tf.float32),   # ADAPT: feat_dim, not 24
         tf.TensorSpec((1,), tf.int32)),
        tf.TensorSpec((chunk_size, 1), tf.float32),
    )
    return (tf.data.Dataset.from_generator(gen, output_signature=sig)
            .batch(batch_size).prefetch(tf.data.AUTOTUNE))


# Metrics: nRMSE (PDEBench headline) + R^2. SSIM/Dice/Corr are skipped
def global_r2(y_true, y_pred):
    from sklearn.metrics import r2_score
    return float(r2_score(y_true.flatten(), np.maximum(y_pred, 0.0).flatten()))

# Optuna hyperparameter search - identical search space and mechanism to
#    the DeepONet training pipeline (p, hidden, lr, batch), so the model is
#    selected by the same procedure on this benchmark as on the main data,
#    not hand-picked. Only the data feeder (feat_dim) is the validation copy.
def run_optuna(TH, Xbr_tr, Xtr_tr, Yf_tr, Xbr_vl, Xtr_vl, Yf_vl,
               feat_dim, X, seed, n_trials=20, tune_epochs=30):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        TH.set_seed(seed)
        tf.keras.backend.clear_session()
        p      = trial.suggest_categorical("p",          [64, 128, 256])
        hidden = trial.suggest_categorical("hidden",     [128, 256])
        lr     = trial.suggest_float("learning_rate",    1e-5, 1e-3, log=True)
        bs     = trial.suggest_categorical("batch_size", [4, 8])
        # main pipeline also tunes chunk_size {2048,4096}; here each trajectory
        # is X wide and fits one chunk, so chunk_size = X (no search effect).
        ds_tr = build_dataset_validation(Xbr_tr, Xtr_tr, Yf_tr, bs, X,
                                         feat_dim=feat_dim, shuffle=True)
        ds_vl = build_dataset_validation(Xbr_vl, Xtr_vl, Yf_vl, bs, X,
                                         feat_dim=feat_dim, shuffle=False)
        model = TH.DeepONet(hidden=hidden, p=p)
        opt = tf.keras.optimizers.Adam(lr)
        best = TH.train_model(model, opt, ds_tr, ds_vl,
                              epochs=tune_epochs, patience=8,
                              reduce_patience=5, verbose=False)
        return float(best)

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
    )
    study.optimize(objective, n_trials=n_trials,
                   show_progress_bar=True, catch=(Exception,))
    return study.best_params, float(study.best_value)
def normalized_rmse(y_true, y_pred):
    """PDEBench's headline metric is normalised RMSE (per-trajectory RMSE
    divided by the RMS of the truth, then averaged). This is what the
    published baselines (PINN 0.006, FNO 0.0014, U-Net 0.08) report, so we
    compute it here for a like-for-like order-of-magnitude comparison."""
    yt = y_true.reshape(y_true.shape[0], -1)
    yp = y_pred.reshape(y_pred.shape[0], -1)
    num = np.sqrt(np.mean((yt - yp) ** 2, axis=1))
    den = np.sqrt(np.mean(yt ** 2, axis=1)) + 1e-8
    return float(np.mean(num / den))


# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default=None,
                    help="path to PDEBench ReacDiff_*.hdf5 (1D reaction-diffusion). "
                         "If omitted or missing, auto-downloaded from DaRUS into "
                         "./data/.")
    ap.add_argument("--deeponet", default=None,
                    help="path to DeepONet code (default: ../deeponet/all.py)")
    ap.add_argument("--n-traj", type=int, default=256)
    ap.add_argument("--lead", type=int, default=20,
                    help="predict the field this many steps after the IC")
    ap.add_argument("--epochs", type=int, default=400,
                    help="max epochs for final training (early-stopped)")
    ap.add_argument("--optuna", dest="optuna", action="store_true", default=True,
                    help="run Optuna HP search (default: on, same space as main pipeline)")
    ap.add_argument("--no-optuna", dest="optuna", action="store_false",
                    help="skip Optuna and use fixed --hidden/--p/--lr/--batch")
    ap.add_argument("--n-trials", type=int, default=20)
    ap.add_argument("--tune-epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=128, help="used only with --no-optuna")
    ap.add_argument("--p", type=int, default=128, help="used only with --no-optuna")
    ap.add_argument("--lr", type=float, default=1e-3, help="used only with --no-optuna")
    ap.add_argument("--batch", type=int, default=8, help="used only with --no-optuna")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="results_deeponet")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    deeponet_path = (Path(args.deeponet) if args.deeponet
                     else here.parent / "deeponet" / "all.py")
    TH = load_model_module(deeponet_path)
    TH.set_seed(args.seed)

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    print("\n=== Loading PDEBench 1D diffusion-reaction ===")
    h5_path = ensure_pdebench_file(args.h5)
    tensor, x, t = load_pdebench_1d(h5_path, args.n_traj, args.seed)
    Ntr, T, X = tensor.shape
    lead = min(args.lead, T - 1)
    lead_norm = lead / float(T - 1)

    # operator task: IC (t=0) -> field at t=lead, across the IC family
    ic_field = tensor[:, 0, :]            # (N, X)
    target   = tensor[:, lead, :]         # (N, X)
    print(f"  Operator task: IC(t=0) -> field(t={lead})  over {Ntr} ICs")

    # ADAPT inputs only 
    Xbranch = build_branch_inputs_pdebench(ic_field, lead_norm)     # (N, 7)
    Xtrunk  = build_trunk_inputs_pdebench(ic_field, x)              # (N, X, 2)
    Yf      = target[:, :, None].astype(np.float32)                 # (N, X, 1)
    feat_dim = Xtrunk.shape[-1]                                     # = 2
    print(f"  Branch (N,7) | Trunk (N,{X},{feat_dim}) | Target (N,{X},1)")

    # 70/10/20 split over the IC family (train / val for tuning+early stop / test)
    n_tr = int(round(0.70 * Ntr))
    n_vl = int(round(0.10 * Ntr))
    Xbr_tr, Xtr_tr, Yf_tr = Xbranch[:n_tr], Xtrunk[:n_tr], Yf[:n_tr]
    Xbr_vl, Xtr_vl, Yf_vl = Xbranch[n_tr:n_tr+n_vl], Xtrunk[n_tr:n_tr+n_vl], Yf[n_tr:n_tr+n_vl]
    Xbr_te, Xtr_te, Yf_te = Xbranch[n_tr+n_vl:], Xtrunk[n_tr+n_vl:], Yf[n_tr+n_vl:]
    print(f"  split: train {len(Xbr_tr)} | val {len(Xbr_vl)} | test {len(Xbr_te)}")

    # Hyperparameters: Optuna (same search space as the DeepONet pipeline) or
    # fixed values with --no-optuna.
    if args.optuna:
        print(f"\n=== Optuna: {args.n_trials} trials x {args.tune_epochs} epochs "
              f"(same space as main pipeline) ===")
        best, optuna_val = run_optuna(
            TH, Xbr_tr, Xtr_tr, Yf_tr, Xbr_vl, Xtr_vl, Yf_vl,
            feat_dim=feat_dim, X=X, seed=args.seed,
            n_trials=args.n_trials, tune_epochs=args.tune_epochs)
        print(f"  best HP: {best}  |  val_loss = {optuna_val:.6f}")
    else:
        best = {"hidden": args.hidden, "p": args.p,
                "learning_rate": args.lr, "batch_size": args.batch}
        optuna_val = None
        print(f"\n=== Fixed HP (no Optuna): {best} ===")

    # Final training with the selected HP. The DeepONet model and train_model
    # are imported unchanged; the gated trunk's first Dense sizes itself to the
    # 2-feature input automatically, so the architecture is identical to the
    # main pipeline - only the per-point feature count differs (data, not model).
    tf.keras.backend.clear_session(); TH.set_seed(args.seed)
    model = TH.DeepONet(hidden=best["hidden"], p=best["p"])
    opt = tf.keras.optimizers.Adam(best["learning_rate"])
    ds_tr = build_dataset_validation(Xbr_tr, Xtr_tr, Yf_tr, best["batch_size"], X,
                                     feat_dim=feat_dim, shuffle=True)
    ds_vl = build_dataset_validation(Xbr_vl, Xtr_vl, Yf_vl, best["batch_size"], X,
                                     feat_dim=feat_dim, shuffle=False)

    print("\n=== Final training (train_model, unchanged) ===")
    t0 = time.time()
    TH.train_model(model, opt, ds_tr, ds_vl,
                   epochs=args.epochs, patience=40, reduce_patience=15,
                   verbose=True)
    train_s = time.time() - t0

    # Evaluate: nRMSE (PDEBench headline) + R^2. SSIM/Dice/Corr are not
    # computed - no published baseline, and ill-defined on dense 1D fields.
    print("\nEvaluating (held-out ICs)")
    Yp = TH.predict_full(model, Xbr_te, Xtr_te) # (n_te, X, 1)
    Yp = np.asarray(Yp).reshape(Yf_te.shape)

    nrmse = normalized_rmse(Yf_te, Yp)
    r2 = global_r2(Yf_te, Yp)

    baselines = {"FNO": 0.0014, "U-Net": 0.08, "PINN": 0.006}
    order_ok = {k: (0.1 <= nrmse / v <= 10.0) for k, v in baselines.items()}

    print(f"\n  DeepONet nRMSE = {nrmse:.4f}")
    print(f"  DeepONet R^2   = {r2:.4f}")
    print(f"  PDEBench baselines  FNO {baselines['FNO']}  "
          f"U-Net {baselines['U-Net']}  PINN {baselines['PINN']}  (nRMSE)")
    print(f"  same order of magnitude as: "
          f"{[k for k,v in order_ok.items() if v]}")

    # save CSV + JSON
    import csv
    csv_path = outdir / "deeponet_pdebench_validation.csv"
    with open(csv_path, "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["model", "dataset", "metric", "my_value",
                    "baseline", "baseline_value", "same_order_of_magnitude"])
        for k, v in baselines.items():
            w.writerow(["DeepONet", "PDEBench 1D diffusion-reaction", "nRMSE",
                        f"{nrmse:.4f}", k, v, order_ok[k]])
        w.writerow(["DeepONet", "PDEBench 1D diffusion-reaction", "R2",
                    f"{r2:.4f}", "", "", ""])
    json_path = outdir / "deeponet_pdebench_validation.json"
    with open(json_path, "w") as fj:
        json.dump({
            "model": "DeepONet (imported unchanged from all.py)",
            "dataset": "PDEBench 1D diffusion-reaction (family of ICs)",
            "operator_task": f"IC(t=0) -> field(t={lead})",
            "n_trajectories": int(Ntr),
            "split": {"train": len(Xbr_tr), "val": len(Xbr_vl), "test": len(Xbr_te)},
            "optuna": bool(args.optuna),
            "best_params": best,
            "optuna_best_val_loss": optuna_val,
            "nRMSE": nrmse,
            "R2": r2,
            "pdebench_baselines_nRMSE": baselines,
            "within_order_of_magnitude": order_ok,
            "train_seconds": round(train_s, 1),
            "seed": args.seed,
        }, fj, indent=2)
    print(f"\n  wrote {csv_path}")
    print(f"  wrote {json_path}")

    # plots: prediction vs truth + error, for a few test trajectories
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = min(3, Yp.shape[0])
    fig, axes = plt.subplots(2, k, figsize=(4 * k, 6))
    if k == 1:
        axes = axes.reshape(2, 1)
    xs = np.linspace(0, 1, X)
    for j in range(k):
        axes[0, j].plot(xs, Yf_te[j, :, 0], label="truth", lw=2)
        axes[0, j].plot(xs, Yp[j, :, 0], "--", label="DeepONet", lw=2)
        axes[0, j].set_title(f"test traj {j}  (t={lead})")
        axes[0, j].legend(fontsize=8)
        axes[1, j].plot(xs, np.abs(Yf_te[j, :, 0] - Yp[j, :, 0]), color="crimson")
        axes[1, j].set_title("|error|"); axes[1, j].set_xlabel("x")
    fig.suptitle(f"DeepONet on PDEBench 1D diffusion-reaction  "
                 f"(nRMSE={nrmse:.4f})", fontweight="bold")
    fig.tight_layout()
    png = outdir / "deeponet_pdebench_pred.png"
    fig.savefig(png, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {png}")

    print("\nDONE.")


if __name__ == "__main__":
    main()