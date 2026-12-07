#!/usr/bin/env python3
"""
PINN for the 1D heat equation (CISC889 NN vs. PINN project).

    u_t = alpha * u_xx,   (x, t) in [0, 1] x [0, 1]
    u(x, 0) = sin(pi x),  u(0, t) = u(1, t) = 0
    exact:  u(x, t) = exp(-alpha pi^2 t) sin(pi x)

Loss = lam_data*L_data + lam_pde*L_PDE + lam_bc*L_BC + lam_ic*L_IC   (proposal eq. 3)

Every metric is computed against the ANALYTICAL solution, not the stored labels,
so noisy test labels (if any) can't bias the comparison.

Examples (shared dataset from generate_data.py, same flags as train_nn.py)
--------
  python train_pinn.py --pattern sensor --n-train 100                # 5 sensors, clean
  python train_pinn.py --pattern sensor --n-train 100 --noise 0.05   # same labels + 5% noise
  python train_pinn.py --pattern sensor --n-train 100 --no-data      # physics only, no labels
  python train_pinn.py --pattern sensor --n-train 100 --alpha-pde 0.12   # misspecified physics (+20%)

Generic examples
--------
  # see what is inside a dataset file
  python train_pinn.py --data data/heat1d_alpha0.1_seed0.npz --list-keys

  # quick smoke test (~1-2 min on CPU)
  python train_pinn.py --data <file>.npz --out runs/smoke --quick

  # full run
  python train_pinn.py --data <file>.npz --out runs/pinn_fixed5_clean --seed 0
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


# ----------------------------------------------------------------------------- data
def exact(x, t, alpha):
    return np.exp(-alpha * np.pi ** 2 * t) * np.sin(np.pi * x)


def _pick(d, names):
    for n in names:
        if n in d.files:
            return d[n]
    return None


def _flat(a):
    return np.asarray(a, dtype=np.float64).reshape(-1)


def _from_keys(d, keys):
    keys = [k.strip() for k in keys.split(",")]
    if len(keys) == 3:
        return _flat(d[keys[0]]), _flat(d[keys[1]]), _flat(d[keys[2]])
    if len(keys) == 2:
        X = np.asarray(d[keys[0]], dtype=np.float64).reshape(-1, 2)
        return X[:, 0].copy(), X[:, 1].copy(), _flat(d[keys[1]])
    raise ValueError("keys must be 'x,t,u' or 'X,u'")


def _grid(d, alpha):
    """Return flattened (x, t, u) for the reference grid if the file stores one."""
    xg, tg, ug = _pick(d, ["x_grid", "x"]), _pick(d, ["t_grid", "t"]), _pick(d, ["u_grid", "u"])
    if xg is None or tg is None or ug is None:
        return None
    xg, tg, ug = map(lambda a: np.asarray(a, np.float64), (xg, tg, ug))
    if xg.shape == ug.shape:                       # already meshed
        return xg.reshape(-1), tg.reshape(-1), ug.reshape(-1)
    xg, tg = xg.reshape(-1), tg.reshape(-1)
    # 1D axes + 2D field: orientation is ambiguous, so pick the one matching the exact solution
    best = None
    for ij in ("ij", "xy"):
        X, T = np.meshgrid(xg, tg, indexing=ij)
        if X.shape != ug.shape:
            continue
        err = np.abs(exact(X, T, alpha) - ug).max()
        if best is None or err < best[0]:
            best = (err, X.reshape(-1), T.reshape(-1), ug.reshape(-1))
    return None if best is None else best[1:]


def load_split(d, split, alpha, override=None):
    if override:
        return _from_keys(d, override)
    s = split
    X = _pick(d, [f"X_{s}", f"xt_{s}", f"{s}_X", f"{s}_xt", f"inputs_{s}"])
    u = _pick(d, [f"u_{s}", f"y_{s}", f"{s}_u", f"{s}_y", f"U_{s}", f"Y_{s}"])
    if X is not None and u is not None:
        X = np.asarray(X, np.float64).reshape(-1, 2)
        return X[:, 0].copy(), X[:, 1].copy(), _flat(u)
    x, t = _pick(d, [f"x_{s}", f"{s}_x"]), _pick(d, [f"t_{s}", f"{s}_t"])
    if x is not None and t is not None and u is not None:
        return _flat(x), _flat(t), _flat(u)
    idx = _pick(d, [f"{s}_idx", f"idx_{s}", f"{s}_indices", f"{s}_index"])
    g = _grid(d, alpha) if idx is not None else None
    if idx is not None and g is not None:
        idx = np.asarray(idx).reshape(-1).astype(int)
        x, t, ug = g
        u_lab = _pick(d, [f"u_{s}", f"y_{s}", f"{s}_u", f"{s}_y"])   # noisy labels may be stored separately
        return x[idx], t[idx], (_flat(u_lab) if u_lab is not None else ug[idx])
    return None


# ---------------------------------------------------------------------------- model
class MLP(nn.Module):
    """(x, t) -> u. Must use a smooth activation: ReLU has u_xx = 0 almost everywhere."""

    def __init__(self, width=50, depth=4, act="tanh"):
        super().__init__()
        A = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU, "sin": None}[act]
        layers, d = [], 2
        for _ in range(depth):
            layers += [nn.Linear(d, width), A() if A else Sin()]
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))


class Sin(nn.Module):
    def forward(self, z):
        return torch.sin(z)


def pde_residual(model, x, t, alpha, create_graph=True):
    """r = u_t - alpha * u_xx, via autograd. Works for any model(x, t) with smooth activations."""
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    u = model(x, t)
    u_t, u_x = torch.autograd.grad(u, (t, x), torch.ones_like(u), create_graph=True)
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=create_graph)[0]
    return u_t - alpha * u_xx


# ------------------------------------------------------------------------- training
def sample_points(a, gen, device):
    r = lambda n: torch.rand(n, 1, generator=gen)
    xr, tr = r(a.n_colloc), r(a.n_colloc)
    xb = torch.cat([torch.zeros(a.n_bc, 1), torch.ones(a.n_bc, 1)])          # 200 per end
    tb = torch.cat([r(a.n_bc), r(a.n_bc)])
    xi, ti = r(a.n_ic), torch.zeros(a.n_ic, 1)
    return [z.to(device) for z in (xr, tr, xb, tb, xi, ti)]


def compute_losses(model, pts, data, alpha):
    xr, tr, xb, tb, xi, ti = pts
    L = {
        "pde": pde_residual(model, xr, tr, alpha).pow(2).mean(),
        "bc": model(xb, tb).pow(2).mean(),
        "ic": (model(xi, ti) - torch.sin(math.pi * xi)).pow(2).mean(),
    }
    if data is not None:
        L["data"] = (model(data[0], data[1]) - data[2]).pow(2).mean()
    return L


def total(L, lam):
    return sum(lam[k] * v for k, v in L.items())


def rel_l2(pred, true):
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))


@torch.no_grad()
def predict(model, x, t, device, bs=20000):
    out = []
    for i in range(0, len(x), bs):
        xx = torch.tensor(x[i:i + bs], dtype=torch.float32, device=device).view(-1, 1)
        tt = torch.tensor(t[i:i + bs], dtype=torch.float32, device=device).view(-1, 1)
        out.append(model(xx, tt).cpu().numpy().reshape(-1))
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/heat1d_alpha0.1_seed0.npz")
    p.add_argument("--out", default=None, help="output folder (generic format); default runs/<name>")
    p.add_argument("--out-dir", default="results", help="output folder for the shared-dataset format")
    p.add_argument("--name", default=None, help="default pinn_<pattern>_n<n-train>[_noise<pct>pct]")
    p.add_argument("--pattern", choices=("random", "sensor"), default="random",
                   help="shared dataset: random -> train_pool_idx[:n], sensor -> train_sensor_idx[:n]")
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--noise", type=float, default=0.0, help="label noise as a fraction of std(u), e.g. 0.05")
    p.add_argument("--list-keys", action="store_true", help="print the arrays in --data and exit")
    p.add_argument("--train-keys", help="override: 'x,t,u' or 'X,u' key names for the labels")
    p.add_argument("--test-keys", help="override: 'x,t,u' or 'X,u' key names for the test set")
    p.add_argument("--alpha", type=float, help="defaults to the 'alpha' stored in --data")
    p.add_argument("--alpha-pde", type=float,
                   help="misspecified physics: diffusivity used ONLY in the PINN residual loss; "
                        "labels, test targets and reported residuals keep the true alpha")
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), help="default: cuda > mps > cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=50)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--act", default="tanh", choices=["tanh", "silu", "gelu", "sin"])
    p.add_argument("--adam-steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lbfgs-iters", type=int, default=500)
    p.add_argument("--n-colloc", type=int, default=10000)
    p.add_argument("--n-bc", type=int, default=200, help="points per boundary (x=0 and x=1)")
    p.add_argument("--n-ic", type=int, default=200)
    p.add_argument("--resample-every", type=int, default=500)
    p.add_argument("--lam-data", type=float, default=1.0)
    p.add_argument("--lam-pde", type=float, default=1.0)
    p.add_argument("--lam-bc", type=float, default=1.0)
    p.add_argument("--lam-ic", type=float, default=1.0)
    p.add_argument("--no-data", action="store_true", help="physics-only PINN (ignores labels)")
    p.add_argument("--quick", action="store_true", help="smoke test: 2000 Adam steps, 100 L-BFGS iters")
    p.add_argument("--log-every", type=int, default=500)
    a = p.parse_args()
    if a.quick:
        a.adam_steps, a.lbfgs_iters = 2000, 100

    d = np.load(a.data, allow_pickle=True)
    if a.list_keys:
        for k in d.files:
            v = d[k]
            print(f"{k:28s} shape={getattr(v, 'shape', None)} dtype={getattr(v, 'dtype', None)}")
        return

    alpha = a.alpha if a.alpha is not None else (float(d["alpha"]) if "alpha" in d.files else None)
    if alpha is None:
        raise SystemExit("No 'alpha' in the file; pass --alpha.")
    alpha_pde = a.alpha_pde if a.alpha_pde is not None else alpha     # what the residual loss believes

    shared = "train_sensor_idx" in d.files and "test_spatial_idx" in d.files
    eval_sets = {}
    if shared:
        # Same layout as generate_data.py / train_nn.py: flat k = i * nt + j  <->  (x[i], t[j])
        xa, ta = np.asarray(d["x"], np.float64), np.asarray(d["t"], np.float64)
        x_flat, t_flat = np.repeat(xa, len(ta)), np.tile(ta, len(xa))
        u_flat = np.asarray(d["u"], np.float64).reshape(-1)
        assert np.abs(u_flat - exact(x_flat, t_flat, alpha)).max() < 1e-6, "grid layout mismatch"
        src = d["train_pool_idx"] if a.pattern == "random" else d["train_sensor_idx"]
        if a.pattern == "sensor" and a.n_train % len(d["sensor_x_idx"]):
            raise SystemExit("--n-train must be a multiple of the number of sensors")
        idx = np.asarray(src[:a.n_train]).astype(int)
        try:   # use Gina's function so the labels are bit-for-bit the NN's labels
            import sys
            sys.path.insert(0, str(Path(a.data).resolve().parent.parent))
            sys.path.insert(0, ".")
            from train_nn import training_labels
            utr = np.asarray(training_labels(d, idx, a.noise), np.float64).reshape(-1)
            label_src = "train_nn.training_labels"
        except ImportError:
            utr = u_flat[idx] + (a.noise * float(d["noise_scale"]) * d["noise_z"][idx] if a.noise else 0)
            label_src = "formula from README"
        train = (x_flat[idx], t_flat[idx], utr)
        for k in ("test_spatial", "test_random", "val"):
            if f"{k}_idx" in d.files:
                j = np.asarray(d[f"{k}_idx"]).astype(int)
                eval_sets[k] = (x_flat[j], t_flat[j])
        test = (*eval_sets["test_spatial"], None)
        name = a.name or f"pinn_{a.pattern}_n{a.n_train}" + (f"_noise{a.noise * 100:g}pct" if a.noise else "")
        if a.no_data and not a.name:
            name = "pinn_physics_only"
        if a.alpha_pde is not None and not a.name:
            name += f"_alphapde{a.alpha_pde:g}"
        out = Path(a.out_dir)
        print(f"shared dataset: pattern={a.pattern} n_train={a.n_train} noise={a.noise} labels via {label_src}")
    else:
        train = load_split(d, "train", alpha, a.train_keys)
        if train is None:
            raise SystemExit("Couldn't find training labels. Run --list-keys and pass --train-keys x,t,u")
        test = load_split(d, "test", alpha, a.test_keys)
        if test is None:
            print("WARNING: no test split found; reporting full-grid and unobserved-x metrics only. "
                  "Use --test-keys so the numbers are comparable to the NN baseline.")
        else:
            eval_sets["test"] = (test[0], test[1])
        name = "pinn"
        out = Path(a.out or "runs/pinn")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = a.device or ("cuda" if torch.cuda.is_available() else
                          ("mps" if torch.backends.mps.is_available() else "cpu"))
    gen = torch.Generator().manual_seed(a.seed)
    out.mkdir(parents=True, exist_ok=True)

    xtr, ttr, utr = train
    label_noise = utr - exact(xtr, ttr, alpha)              # realised noise vs. truth
    sensors = np.unique(np.round(xtr, 8))
    print(f"device={device} alpha={alpha} alpha_pde={alpha_pde} n_labels={len(xtr)} unique_x={len(sensors)} "
          f"label_noise_rms={np.sqrt(np.mean(label_noise ** 2)):.4g}")

    f32 = lambda z: torch.tensor(z, dtype=torch.float32, device=device).view(-1, 1)
    data = None if a.no_data else (f32(xtr), f32(ttr), f32(utr))
    lam = {"data": a.lam_data, "pde": a.lam_pde, "bc": a.lam_bc, "ic": a.lam_ic}

    model = MLP(a.width, a.depth, a.act).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, a.adam_steps // 4), gamma=0.5)

    hist = []
    t0 = time.perf_counter()
    pts = sample_points(a, gen, device)
    for step in range(1, a.adam_steps + 1):
        if step > 1 and (step - 1) % a.resample_every == 0:
            pts = sample_points(a, gen, device)
        opt.zero_grad(set_to_none=True)
        L = compute_losses(model, pts, data, alpha_pde)
        loss = total(L, lam)
        loss.backward()
        opt.step()
        sched.step()
        if step % a.log_every == 0 or step == 1:
            rec = {"step": step, "phase": "adam", "loss": loss.item(), **{k: v.item() for k, v in L.items()}}
            hist.append(rec)
            print(" ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))

    # L-BFGS fine-tune on a fixed point set; keep Adam weights if it diverges
    if a.lbfgs_iters > 0:
        pts = sample_points(a, gen, device)
        before = total(compute_losses(model, pts, data, alpha_pde), lam).item()
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=a.lbfgs_iters,
                                  history_size=50, tolerance_grad=1e-9, tolerance_change=1e-12,
                                  line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad(set_to_none=True)
            l = total(compute_losses(model, pts, data, alpha_pde), lam)
            l.backward()
            return l

        lbfgs.step(closure)
        L = compute_losses(model, pts, data, alpha_pde)
        after = total(L, lam).item()
        if not math.isfinite(after) or after > before:
            model.load_state_dict(backup)
            print(f"L-BFGS did not improve ({before:.3e} -> {after:.3e}); reverted to Adam weights")
        else:
            rec = {"step": a.adam_steps + a.lbfgs_iters, "phase": "lbfgs", "loss": after,
                   **{k: v.item() for k, v in L.items()}}
            hist.append(rec)
            print(f"L-BFGS: {before:.3e} -> {after:.3e}")
    if device == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0

    # ------------------------------------------------------------------ evaluation
    model.eval()
    g = np.linspace(0, 1, 100)
    XG, TG = np.meshgrid(g, g, indexing="ij")
    xg, tg = XG.reshape(-1), TG.reshape(-1)
    ug = exact(xg, tg, alpha)
    t1 = time.perf_counter()
    pg = predict(model, xg, tg, device)
    if device == "cuda":
        torch.cuda.synchronize()
    infer_time = time.perf_counter() - t1

    r = pde_residual(model, f32(xg), f32(tg), alpha, create_graph=False).detach().cpu().numpy().reshape(-1)
    m = {
        "data": a.data, "seed": a.seed, "alpha": alpha, "alpha_pde": alpha_pde,
        "alpha_pde_ratio": alpha_pde / alpha, "physics_only": a.no_data,
        "n_labels": int(len(xtr)), "n_unique_label_x": int(len(sensors)),
        "label_noise_rms": float(np.sqrt(np.mean(label_noise ** 2))),
        "rel_l2_full_grid": rel_l2(pg, ug),
        "residual_l2_norm_grid": float(np.linalg.norm(r)),
        "residual_rms_grid": float(np.sqrt(np.mean(r ** 2))),
        "train_time_s": train_time, "infer_time_grid_s": infer_time, "device": device,
        "final_losses": {k: v for k, v in hist[-1].items() if k not in ("step", "phase")},
        "args": vars(a),
    }
    if alpha_pde != alpha:     # residual under the (wrong) diffusivity the model was trained with
        rp = pde_residual(model, f32(xg), f32(tg), alpha_pde, create_graph=False).detach().cpu().numpy()
        m["residual_rms_grid_alpha_pde"] = float(np.sqrt(np.mean(rp ** 2)))
    if data is not None:
        nv = float(np.mean(label_noise ** 2))
        m["data_mse_over_noise_var"] = m["final_losses"]["data"] / nv if nv > 1e-12 else None

    # grid columns whose x never appears among the labels (meaningful for fixed sensors)
    if len(sensors) <= 50:
        unobs = ~np.isin(np.round(xg, 8), sensors)
        if unobs.any():
            m["rel_l2_grid_unobserved_x"] = rel_l2(pg[unobs], ug[unobs])

    save = {"x_grid": xg, "t_grid": tg, "u_pred_grid": pg, "u_exact_grid": ug, "residual_grid": r,
            "train_x": xtr, "train_t": ttr, "train_u": utr}
    for k, (ex_, et_) in eval_sets.items():
        p_ = predict(model, ex_, et_, device)
        u_ = exact(ex_, et_, alpha)
        m[f"rel_l2_{k}"] = rel_l2(p_, u_)
        save.update({f"x_{k}": ex_, f"t_{k}": et_, f"u_pred_{k}": p_, f"u_exact_{k}": u_})
    first = next(iter(eval_sets), None)       # test_spatial (held-out locations) for the shared dataset
    if first is not None:
        ex, et = eval_sets[first]
        pt, ut = save[f"u_pred_{first}"], save[f"u_exact_{first}"]
        m["rel_l2_vs_time_on"] = first
    else:
        ex, et, pt, ut = xg, tg, pg, ug
    # error vs. time on the evaluation points
    tk = np.round(et, 8)
    m["rel_l2_vs_time"] = {f"{tv:.4f}": rel_l2(pt[tk == tv], ut[tk == tv])
                           for tv in np.unique(tk) if np.linalg.norm(ut[tk == tv]) > 1e-12}

    m["name"] = name
    torch.save(model.state_dict(), out / f"{name}_model.pt")
    np.savez(out / f"{name}_predictions.npz", **save)
    (out / f"{name}_history.json").write_text(json.dumps(hist, indent=1))
    (out / f"{name}_metrics.json").write_text(json.dumps(m, indent=2, default=str))
    keys = ["rel_l2_test_spatial", "rel_l2_test_random", "rel_l2_val", "rel_l2_test",
            "rel_l2_grid_unobserved_x", "rel_l2_full_grid", "residual_rms_grid",
            "data_mse_over_noise_var", "train_time_s"]
    print("\n".join(f"{k:28s} {m[k]}" for k in keys if k in m))
    print(f"saved {name}_* to {out}/")


if __name__ == "__main__":
    main()
