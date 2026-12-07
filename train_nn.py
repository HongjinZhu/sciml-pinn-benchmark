"""Train the standard (purely supervised) MLP baseline on the shared split.

Loads the .npz written by generate_data.py, fits (x, t) -> u with MSE on the
labeled training points, and exports predictions on both held-out sets with
their coordinates and reference temperatures.

Run `python train_nn.py --sanity-check` first: it only checks that the
network can memorize a tiny batch.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    """(x, t) -> u. The PINN should reuse this architecture."""

    def __init__(self, hidden=50, depth=4):
        super().__init__()
        layers, width = [], 2
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.Tanh()]
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:  # same init as train_pinn.py's MLP
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xt):
        return self.net(xt)


def load_points(data, idx):
    xt = np.stack([data["x_flat"][idx], data["t_flat"][idx]], axis=1)
    u = data["u_flat"][idx][:, None]
    return (torch.tensor(xt, dtype=torch.float32),
            torch.tensor(u, dtype=torch.float32))


def training_indices(data, pattern, n_train):
    """The labeled points for one experiment; the PINN must use the same ones."""
    source = data["train_pool_idx" if pattern == "random" else "train_sensor_idx"]
    if n_train > len(source):
        raise SystemExit(f"{pattern} pattern has only {len(source)} labels")
    if pattern == "sensor" and n_train % len(data["sensor_x_idx"]):
        raise SystemExit("--n-train must be a multiple of the number of sensors")
    return source[:n_train]


def training_labels(data, idx, noise):
    """Labels for the training points at noise level `noise` (0.05 = 5%).

    Uses the fixed draw stored in the data file, so the NN and the PINN get
    identical noisy labels. Validation and test labels stay clean.
    """
    u = data["u_flat"][idx]
    if noise:
        u = u + noise * float(data["noise_scale"]) * data["noise_z"][idx]
    return u


def default_name(pattern, n_train, noise, ic_bc=False):
    name = f"nn_{'icbc_' if ic_bc else ''}{pattern}_n{n_train}"
    return name + (f"_noise{noise * 100:g}pct" if noise else "")


def rel_l2(pred, true):
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))


class InitialBoundaryLoss:
    """The PINN's initial- and boundary-condition penalties, without the PDE.

    Mirrors train_pinn.py: n_bc random times on each end of the rod with
    target 0, n_ic random positions at t = 0 with target sin(pi x), redrawn
    every `resample_every` steps, each term a mean squared error with unit
    weight. Call with step=None to keep the current points (the L-BFGS stage
    draws one fresh set and then holds it fixed). Adding this to the data
    loss gives the NN the same initial and
    boundary information the PINN has, so the only remaining difference
    between the two models is the heat equation residual.
    """

    def __init__(self, seed, n_bc=200, n_ic=200, resample_every=500, device="cpu"):
        self.gen = torch.Generator().manual_seed(seed)
        self.device = device
        self.n_bc, self.n_ic, self.resample_every = n_bc, n_ic, resample_every
        self.last = {}

    def _sample(self):
        r = lambda n: torch.rand(n, 1, generator=self.gen)
        x_bc = torch.cat([torch.zeros(self.n_bc, 1), torch.ones(self.n_bc, 1)])
        self.xt_bc = torch.cat([x_bc, r(2 * self.n_bc)], dim=1)
        x_ic = r(self.n_ic)
        self.xt_ic = torch.cat([x_ic, torch.zeros(self.n_ic, 1)], dim=1)
        self.u_ic = torch.sin(math.pi * x_ic)
        self.xt_bc, self.xt_ic, self.u_ic = (z.to(self.device) for z in
                                             (self.xt_bc, self.xt_ic, self.u_ic))

    def __call__(self, model, step):
        if step is not None and (step - 1) % self.resample_every == 0:
            self._sample()
        bc = model(self.xt_bc).pow(2).mean()
        ic = (model(self.xt_ic) - self.u_ic).pow(2).mean()
        self.last = {"final_bc_mse": bc.item(), "final_ic_mse": ic.item()}
        return bc + ic


def fit(model, xt, u, steps, lr, xt_val=None, u_val=None, log_every=0,
        extra_loss=None, lbfgs_iters=0):
    """Full-batch Adam with StepLR (halve the lr every steps // 4 steps), then
    `lbfgs_iters` of L-BFGS, the same recipe as train_pinn.py. L-BFGS is
    undone if it ends with a higher (or non-finite) objective. The model is
    left with the final weights; there is no checkpoint selection.

    `extra_loss` is an optional callable (model, step) -> penalty added to
    the data MSE; for L-BFGS it is evaluated on one freshly drawn, then fixed,
    point set (step=None). Returns (data MSE, validation MSE or None,
    whether the L-BFGS result was kept), all for the final model."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, steps // 4), gamma=0.5)
    loss_fn = nn.MSELoss()
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = loss_fn(model(xt), u)
        total = loss if extra_loss is None else loss + extra_loss(model, step)
        total.backward()
        opt.step()
        sched.step()
        if xt_val is not None and log_every and step % log_every == 0:
            with torch.no_grad():
                val = loss_fn(model(xt_val), u_val).item()
            print(f"step {step:6d}  train mse {loss.item():.3e}  val mse {val:.3e}")

    lbfgs_kept = False
    if lbfgs_iters > 0:
        if extra_loss is not None:
            extra_loss._sample()  # fresh point set, fixed for all of L-BFGS

        def objective():
            loss = loss_fn(model(xt), u)
            return loss if extra_loss is None else loss + extra_loss(model, None)

        before = objective().item()
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs_iters,
                                  history_size=50, tolerance_grad=1e-9, tolerance_change=1e-12,
                                  line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad(set_to_none=True)
            l = objective()
            l.backward()
            return l

        lbfgs.step(closure)
        with torch.no_grad():
            after = objective().item()
        if not math.isfinite(after) or after > before:
            model.load_state_dict(backup)
            print(f"L-BFGS did not improve ({before:.3e} -> {after:.3e}); reverted to Adam weights")
        else:
            lbfgs_kept = True
            print(f"L-BFGS: {before:.3e} -> {after:.3e}")

    with torch.no_grad():  # metrics of the final model
        train_mse = loss_fn(model(xt), u).item()
        val_mse = None if xt_val is None else loss_fn(model(xt_val), u_val).item()
        if extra_loss is not None:
            extra_loss(model, None)  # refresh .last on the last point set used
    return train_mse, val_mse, lbfgs_kept


def sanity_check(data, args):
    """A healthy model and training loop must drive the loss on 8 points to ~0."""
    torch.manual_seed(args.seed)
    xt, u = load_points(data, data["train_idx"][:8])
    model = MLP(args.hidden, args.depth)
    loss, _, _ = fit(model, xt, u, steps=3000, lr=args.lr,
                     lbfgs_iters=args.lbfgs_iters)
    print(f"tiny-batch (8 points) final mse: {loss:.3e}")
    assert loss < 1e-6, "model failed to fit a tiny batch"
    print("sanity check passed")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path("data/heat1d_alpha0.1_seed0.npz"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--pattern", choices=("random", "sensor"), default="random",
                   help="random: train_pool_idx[:n]; sensor: train_sensor_idx[:n]")
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--noise", type=float, default=0.0,
                   help="label noise level as a fraction of std(u), e.g. 0.05")
    p.add_argument("--ic-bc", action="store_true",
                   help="also penalize initial- and boundary-condition error, "
                        "as the PINN does (no PDE residual)")
    p.add_argument("--n-bc", type=int, default=200, help="points per boundary")
    p.add_argument("--n-ic", type=int, default=200)
    p.add_argument("--resample-every", type=int, default=500)
    p.add_argument("--name", default=None,
                   help="default nn_[icbc_]<pattern>_n<n-train>[_noise<pct>pct]")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lbfgs-iters", type=int, default=500,
                   help="L-BFGS iterations after Adam, as in train_pinn.py")
    p.add_argument("--hidden", type=int, default=50)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seed", type=int, default=0, help="model init seed")
    p.add_argument("--sanity-check", action="store_true")
    args = p.parse_args()

    data = np.load(args.data)
    if args.sanity_check:
        sanity_check(data, args)
        return

    name = args.name or default_name(args.pattern, args.n_train, args.noise,
                                     args.ic_bc)
    train_idx = training_indices(data, args.pattern, args.n_train)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    xt_train, _ = load_points(data, train_idx)
    xt_train = xt_train.to(device)
    train_u = training_labels(data, train_idx, args.noise)
    u_train = torch.tensor(train_u[:, None], dtype=torch.float32, device=device)
    xt_val, u_val = (z.to(device) for z in load_points(data, data["val_idx"]))
    print(f"training on {len(u_train)} labels, validating on {len(u_val)}")

    model = MLP(args.hidden, args.depth).to(device)
    extra = (InitialBoundaryLoss(args.seed, args.n_bc, args.n_ic,
                                 args.resample_every, device) if args.ic_bc else None)
    start = time.perf_counter()
    train_mse, val_mse, lbfgs_kept = fit(model, xt_train, u_train, args.steps, args.lr,
                                         xt_val, u_val, log_every=2000, extra_loss=extra,
                                         lbfgs_iters=args.lbfgs_iters)
    if device == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - start

    export, metrics = {}, {}
    for split in ("test_random", "test_spatial"):
        idx = data[f"{split}_idx"]
        xt, u = load_points(data, idx)
        xt = xt.to(device)
        start = time.perf_counter()
        with torch.no_grad():
            pred = model(xt).cpu().numpy()[:, 0]
        if device == "cuda":
            torch.cuda.synchronize()
        metrics[f"{split}_inference_s"] = time.perf_counter() - start
        true = data["u_flat"][idx]
        export[f"{split}_idx"] = idx
        export[f"{split}_x"] = data["x_flat"][idx]
        export[f"{split}_t"] = data["t_flat"][idx]
        export[f"{split}_u_true"] = true
        export[f"{split}_u_pred"] = pred
        metrics[f"{split}_rel_l2"] = rel_l2(pred, true)

    export["train_idx"] = train_idx
    export["train_u"] = train_u  # the labels actually trained on
    with torch.no_grad():
        fit_pred = model(xt_train).cpu().numpy()[:, 0]
    clean = data["u_flat"][train_idx]
    metrics.update(
        noise=args.noise, noise_sigma=args.noise * float(data["noise_scale"]),
        train_label_rel_l2=rel_l2(train_u, clean),  # noise in the labels
        train_fit_rel_l2_clean=rel_l2(fit_pred, clean),  # model vs clean truth
    )
    if args.pattern == "sensor":
        metrics["sensor_x"] = data["x"][data["sensor_x_idx"]].tolist()
    metrics["ic_bc"] = args.ic_bc
    if args.ic_bc:
        metrics.update(n_bc=args.n_bc, n_ic=args.n_ic,
                       resample_every=args.resample_every, **extra.last)
    metrics.update(
        model="nn", pattern=args.pattern, data=str(args.data),
        alpha=float(data["alpha"]),
        split_seed=int(data["seed"]), model_seed=args.seed,
        n_train=len(u_train), steps=args.steps, lr=args.lr,
        lbfgs_iters=args.lbfgs_iters, lbfgs_kept=lbfgs_kept,
        selection="final_weights", device=device,
        hidden=args.hidden, depth=args.depth,
        final_train_mse=train_mse, final_val_mse=val_mse, train_time_s=train_time,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_dir / f"{name}_predictions.npz", **export)
    torch.save(model.state_dict(), args.out_dir / f"{name}_model.pt")
    (args.out_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"train time {train_time:.1f}s")
    print(f"relative L2  random test: {metrics['test_random_rel_l2']:.4f}  "
          f"held-out x locations: {metrics['test_spatial_rel_l2']:.4f}")
    print(f"saved results to {args.out_dir}/{name}_*")


if __name__ == "__main__":
    main()
