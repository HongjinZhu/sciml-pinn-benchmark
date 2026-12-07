# NN vs. PINN for the 1D Heat Equation

This CISC889 project compares a standard neural network (NN) and a
physics-informed neural network (PINN) for predicting temperature along
a one-dimensional rod. We vary the number of labeled observations and
compare randomly distributed measurements with measurements taken at a
few fixed locations. We ask whether incorporating the heat equation
improves accuracy when measurements are scarce and whether it helps the
model predict temperatures at unobserved locations.

## Documentation

Additional project documentation is available in the `docs/` directory:

- [Research Background and Motivation](docs/research_background.md): Research problem, scientific motivation, research questions, objectives, and related work.
- [Reproducibility Guide](docs/reproducibility_guide.md): Detailed environment setup, dataset generation, training configurations, experimental design, evaluation procedures, sensitivity analysis, and reproducibility limitations.

## Benchmark setup

We model heat diffusion along a one-dimensional rod with constant thermal
diffusivity α > 0 and no internal heat sources. Position x and time t
both range from 0 to 1 on the normalized space–time domain.

| Component | Definition |
| --- | --- |
| Governing equation | ∂u/∂t = α ∂²u/∂x² |
| Initial condition | u(x, 0) = sin(πx) |
| Boundary conditions | u(0, t) = u(1, t) = 0 |
| Analytical solution | u(x, t) = exp(−απ²t) sin(πx) |

We evaluate the analytical solution on a uniform 100 × 100 space–time
grid to generate 10,000 reference samples (x, t, u). The same diffusivity
value is used for data generation and the PINN residual. Its value will
be recorded in the experiment configuration.

## Implementation plan

1. **Generate and verify the reference data.** Evaluate the analytical
   solution on the full grid. Check that the t = 0 slice matches the
   sine profile and that the two endpoint temperatures are zero within
   floating-point tolerance. Save the grid, temperatures, and diffusivity
   so both models use the same reference.

2. **Build the observation sets and evaluation splits.** Use the
   proposed labeled-data budgets of 50, 100, 500, and 1,000 observations.
   For random sampling, draw labeled points from the eligible space–time
   grid. For sparse spatial sampling, draw measurements over time at a
   few fixed spatial locations. Reserve validation and test points
   before drawing training samples. Keep designated test locations out
   of labeled training at every time so we can measure spatial
   generalization. Save the sample indices and seed, and give both
   models identical labeled points for each experiment.

3. **Train the standard NN baseline.** Use a multilayer perceptron (MLP)
   that maps (x, t) to a scalar temperature prediction û(x, t). Train it
   by minimizing mean squared error on the labeled observations. Save
   the trained model, held-out predictions, and runtimes for each
   sampling pattern and data budget.

4. **Train the PINN.** Use the same MLP architecture and labeled
   observations. Add penalties for the heat equation residual, the
   temperature errors at the two rod endpoints, and the error in the
   initial temperature profile. Use automatic differentiation to compute
   the derivatives in the residual.

   **Heat equation residual:** r = ∂û/∂t − α ∂²û/∂x²

   The proposed setup uses 10,000 uniformly sampled interior collocation
   points, resampled every 500 training steps, plus 200 points on each
   boundary and 200 at t = 0. Keep the collocation counts and sampling
   rules consistent across experiments. Start with unit loss weights and
   test gradient-based adaptive weighting as a follow-up. The proposed
   optimizer schedule is 20,000 Adam steps followed by a short L-BFGS
   fine-tuning stage.

5. **Compare models and package the results.** Run the evaluation below
   for each labeled-data budget and observation pattern. Save the
   trained models, predictions, metrics, and figures. Add reproduction
   commands once the scripts are in place, and summarize the findings
   in the final report and presentation.

## Reproducing the current results

Install `numpy`, `matplotlib`, and `torch` (see `requirements.txt`), then:

```bash
python generate_data.py            # reference grid, checks, split, figure
python train_nn.py --sanity-check  # MLP must memorize 8 points
python train_nn.py                 # standard NN on the 100-label random split
python train_nn.py --pattern sensor --n-train 100   # 5 fixed sensors x 20 times
python train_nn.py --pattern sensor --n-train 100 --noise 0.05   # same labels + 5% noise
python train_nn.py --pattern sensor --n-train 100 --ic-bc        # NN + initial/boundary data
```

`--ic-bc` adds the PINN's initial- and boundary-condition penalties to the
NN's data loss (200 points per boundary and 200 at t = 0, redrawn every 500
steps, unit weights) but no PDE residual. Comparing this model with the PINN
isolates what the heat equation term contributes. Results are saved as
`nn_icbc_<pattern>_n<n>[_noise<pct>pct]`.

`generate_data.py` writes `data/heat1d_alpha0.1_seed0.npz`, the shared file
both models load. `u[i, j]` is the temperature at `(x[i], t[j])`, and every
split array holds flat indices `k = i * 100 + j` into `x_flat`, `t_flat`,
and `u_flat`.

| Array | Size | Meaning |
| --- | --- | --- |
| `test_x_idx` | 10 | Held-out interior x locations (indices into `x`) |
| `test_spatial_idx` | 1,000 | Every time at those locations |
| `test_random_idx` | 1,000 | Random held-out points elsewhere |
| `val_idx` | 1,000 | Validation points |
| `train_pool_idx` | 7,000 | Remaining points, shuffled once |
| `train_idx` | 100 | Labeled points, equal to `train_pool_idx[:100]` |
| `sensor_x_idx` | 5 | Fixed sensor locations (indices into `x`): x ≈ 0.16, 0.33, 0.49, 0.67, 0.83 |
| `train_sensor_idx` | 100 | 20 times at each sensor, drawn from `train_pool_idx` |

The sensor labels come from the same training pool, so the validation and
test sets are identical for both patterns. `train_sensor_idx` is ordered
one reading per sensor at a time: `train_sensor_idx[:50]` keeps 10 times
per sensor and is the matching 50-label set
(`python train_nn.py --pattern sensor --n-train 50`).

**Label noise.** The file stores one fixed standard-normal draw per grid
point (`noise_z`, 10,000 values) and `noise_scale` = std(u) over the grid
(0.2364 for α = 0.1). A noisy training label at flat index `k` and noise
level `p` is `u_flat[k] + p * noise_scale * noise_z[k]`, so 5% noise is
additive Gaussian with σ ≈ 0.0118. `training_labels` in `train_nn.py`
builds these labels, and the PINN should call it with the same indices and
level to train on identical values. The clean and noisy runs share the
same training indices, the 1%, 5%, and 10% labels differ only by the scale
factor, and validation and test scoring always use the clean analytical
solution. Each run also saves the labels it trained on as `train_u` in its
predictions file.

The file also stores `alpha` and `seed`. The diffusivity is currently
α = 0.1 (pass `--alpha` to change it); the PINN residual must use the
value stored in the file.

## Evaluation plan

| What we measure | How we compare the models |
| --- | --- |
| Prediction accuracy over time | Compute relative L₂ error against the analytical solution at each evaluated time on the same test points. Plot error versus time to see when predictions diverge from the reference. |
| Spatial generalization | Compute relative L₂ error at the same held-out spatial positions for both models. |
| Physical consistency | Compute the L₂ norm of the heat equation residual for both models on a common set of evaluation points. |
| Data efficiency | Plot test error against the number of labeled observations for each sampling pattern, holding the test set fixed as the budget changes. |
| Computational cost | Record training and inference times under the same hardware conditions. |

**Relative L₂ error** = ‖û − u‖₂ / ‖u‖₂, where û and u are the vectors
of predicted and analytical temperatures at the same evaluation points.

The main comparison is whether the PINN lowers prediction error at small
label budgets and at unobserved locations, and how any gains relate to
the PDE residual and runtime.

## IC/BC ablation across label budgets (single seed)

NN + IC/BC was run for every clean label budget and pattern, so each core
comparison has all three models. Each configuration was run once.

```bash
python train_nn.py --pattern random --n-train 50 --ic-bc   # also 100 500 1000
python train_nn.py --pattern sensor --n-train 50 --ic-bc
```

Relative L₂ error at the held-out locations:

| Labels | NN | NN + IC/BC | PINN |
| --- | --- | --- | --- |
| Random, 50 | 1.19e-02 | 3.17e-03 | 1.93e-04 |
| Random, 100 | 3.15e-03 | 2.61e-03 | 1.66e-04 |
| Random, 500 | 1.36e-03 | 1.35e-03 | 1.60e-04 |
| Random, 1000 | 1.97e-03 | 1.55e-03 | 1.70e-04 |
| Sensor, 50 | 1.01e-01 | 8.19e-04 | 1.79e-04 |
| Sensor, 100 | 4.87e-02 | 1.05e-03 | 2.05e-04 |

With random labels, initial and boundary data help about 4× at 50 labels
and at most 1.3× from 100 labels on; the PDE residual accounts for the
remaining 8–16× gap to the PINN. With sensor labels the split is reversed:
initial and boundary data cut the NN's error by about 50–120×, and the PDE
residual adds another 5×. The same pattern holds on the random test set
(random labels: NN + IC/BC 2.95e-03, 2.67e-03, 1.38e-03, 1.72e-03 for
50–1000 labels).

The PINN column uses the original CUDA runs. The sensitivity tables below
use an Apple MPS rerun of the 100-sensor-label PINN (1.77e-04 instead of
2.05e-04), which shows the size of run-to-run variation. The NN + IC/BC
runs for 100 sensor labels (clean and 5% noise) were trained on CPU and
the other NN + IC/BC runs on CUDA.

## Sensitivity experiments (single seed)

The experiments below use 100 labels, the fixed test sets, model seed 0,
and the default PINN settings. Each configuration was run once, so they
show trends, not statistically tested differences. Errors are relative L₂
against the analytical solution with the true α = 0.1. The PINN runs were
trained on Apple MPS unless noted; the α ratio 1× row is a same-device
rerun of the correct-α PINN and is close to the original results.

### Misspecified physics

`--alpha-pde` changes the diffusivity in the PINN residual loss only. The
labels, the test targets, and the reported residual keep the true α.

```bash
python train_pinn.py --pattern sensor --n-train 100 --alpha-pde 0.11   # also random; 0.05 0.08 0.09 0.1 0.12 0.2
python summarize_misspec.py        # table + figures/misspecified_alpha.png
```

Relative L₂ error at the held-out locations:

| α in residual / true α | Sensor labels | Random labels |
| --- | --- | --- |
| 0.5× | 1.46e-01 | 1.54e-01 |
| 0.8× | 5.52e-02 | 5.85e-02 |
| 0.9× | 2.70e-02 | 2.88e-02 |
| 1× | 1.77e-04 | 1.66e-04 |
| 1.1× | 2.56e-02 | 2.73e-02 |
| 1.2× | 5.01e-02 | 5.34e-02 |
| 2× | 2.01e-01 | 2.16e-01 |
| NN (labels only) | 4.87e-02 | 3.15e-03 |
| NN + IC/BC | 1.05e-03 | 2.61e-03 |

![PINN test error vs. diffusivity error](figures/misspecified_alpha.png)

A 10% error in α raises the PINN's test error by about two orders of
magnitude. With sensor labels the PINN is still about 2× better than the
plain NN at ±10% and roughly even with it at ±20%, while the NN with
initial and boundary data beats every misspecified PINN for both label
patterns. With random
labels the plain NN is already about 9× better than the PINN at ±10%. The
error grows with time (about 7% at t = 1 for ±10%), and the data loss is
the largest loss term after training: at unit weights, 100 labels do not
override the wrong equation.

### Misspecified physics × data loss weight

To test whether trusting the labels more offsets a wrong equation, the
1.1× sensor-label run was repeated with a larger data weight (CUDA; the
λ_data = 1 run is the MPS run from the table above). The names avoid the
patterns the two summary scripts read.

```bash
python train_pinn.py --pattern sensor --n-train 100 --alpha-pde 0.11 --lam-data 10 \
    --name pinn_misspec1.1x_sensor_n100_lamdata10   # also 100
```

Relative L₂ error at the held-out locations, α in residual = 1.1× true α:

| λ_data = 1 | λ_data = 10 | λ_data = 100 | NN | NN + IC/BC | PINN, correct α |
| --- | --- | --- | --- | --- | --- |
| 2.56e-02 | 1.41e-02 | 7.26e-03 | 4.87e-02 | 1.05e-03 | 1.77e-04 |

A larger data weight reduces the damage, by about 3.5× at λ_data = 100,
but does not remove it: the error stays about 7× above the NN with
initial and boundary data and about 40× above the correct-α PINN.

### Data loss weight × label noise

Sensor labels with 0%, 5%, and 10% noise; λ_data varies while the PDE,
boundary, and initial weights stay at 1.

```bash
python train_pinn.py --pattern sensor --n-train 100 --noise 0.05 --lam-data 10 \
    --name pinn_sensor_n100_noise5pct_lamdata10   # names: pinn_sensor_n100[_noise<p>pct]_lamdata<w>
python train_nn.py --pattern sensor --n-train 100 --noise 0.1           # add --ic-bc for NN + IC/BC
python summarize_lamdata_noise.py  # table + figures/lamdata_noise.png
```

Relative L₂ error at the held-out locations:

| Label noise | λ_data = 0.1 | λ_data = 1 | λ_data = 10 | λ_data = 100 | NN | NN + IC/BC |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | 1.45e-04 | 1.77e-04 | 1.98e-04 | 8.74e-04 | 4.87e-02 | 1.05e-03 |
| 5% | 2.29e-04 | 1.47e-03 | 6.57e-03 | 1.38e-02 | 1.40e-01 | 7.15e-03 |
| 10% | 4.31e-04 | 2.88e-03 | 1.31e-02 | 2.94e-02 | 1.65e-01 | 1.34e-02 |

![PINN test error vs. data loss weight](figures/lamdata_noise.png)

With noisy labels, a smaller data weight is better: at 5% noise, lowering
λ_data from 1 to 0.1 cuts the error about 6×, close to the clean-label
level, and λ_data = 100 is about 10× worse than λ_data = 1. Every PINN
configuration still beats the plain NN by at least 5×. Against the NN
with initial and boundary data the margin depends on the weight: with
noisy labels the PINN is about 5× better at λ_data = 1, even at
λ_data = 10, and about 2× worse at λ_data = 100. This ranking
depends on the physics being correct and complete: here the equation with
its initial and boundary conditions already determines the solution, so
trusting the labels less costs nothing. The misspecified-α experiment
shows the opposite case. λ_data = 0.1 was the smallest weight tested.
