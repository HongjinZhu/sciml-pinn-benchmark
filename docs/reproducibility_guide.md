# Reproducibility Guide

## 1. Overview

This guide describes how to reproduce the experiments conducted for the CISC889 Scientific Machine Learning project, "NN vs. PINN for the 1D Heat Equation: Effects of Data Scarcity and Spatial Generalization."

The project investigates how the amount and spatial distribution of labeled temperature observations affect the prediction accuracy, spatial generalization, noise robustness, and physical consistency of neural network models.

Four model variants are evaluated:

- Standard Neural Network (NN).
- Neural Network with initial and boundary condition constraints (NN + IC/BC).
- Physics-Informed Neural Network (PINN).
- Physics-only PINN without labeled temperature observations.

All models use a shared analytical reference dataset and consistent evaluation splits.

The experimental study includes:

- 25 core experimental configurations.
- 23 additional PINN sensitivity configurations.
- 48 distinct experimental configurations in total.
- 52 saved training metrics files, including four baseline-configuration reruns.

The sensitivity experiments investigate thermal diffusivity misspecification, data-loss weighting, observation noise, and the interaction between incorrect physics and data-loss weighting.

For additional research motivation and literature review, see [Research Background](research_background.md).

---

## 2. Repository Structure

The principal repository files and directories are organized as follows. Individual training artifacts are omitted for brevity.

```text
sciml-pinn-benchmark/
├── data/
│   └── heat1d_alpha0.1_seed0.npz
├── docs/
│   ├── research_background.md
│   └── reproducibility_guide.md
├── evaluation/
│   ├── batch_evaluate.py
│   ├── evaluate.py
│   ├── extended_evaluate.py
│   ├── metrics.py
│   └── plots.py
├── figures/
├── results/
│   ├── evaluation/
│   ├── evaluation_batch/
│   └── [training artifacts]
├── generate_data.py
├── train_nn.py
├── train_pinn.py
├── summarize_misspec.py
├── summarize_lamdata_noise.py
├── requirements.txt
└── README.md
```

| File or Directory | Description |
| --- | --- |
| `data/` | Analytical reference dataset and evaluation splits |
| `docs/` | Research background and reproducibility documentation |
| `evaluation/` | Evaluation metrics, comparison scripts, and plotting utilities |
| `figures/` | Generated experimental visualizations |
| `results/` | Model checkpoints, predictions, metrics, and evaluation outputs |
| `generate_data.py` | Generates and verifies the analytical dataset |
| `train_nn.py` | Trains standard NN and NN + IC/BC models |
| `train_pinn.py` | Trains supervised, physics-only, and sensitivity PINN models |
| `summarize_misspec.py` | Summarizes thermal diffusivity sensitivity experiments |
| `summarize_lamdata_noise.py` | Summarizes data-loss weight and noise sensitivity experiments |
| `requirements.txt` | Required Python dependencies |
| `README.md` | Main project overview and execution instructions |

---

## 3. Environment Setup

### 3.1 Clone the Repository

```bash
git clone https://github.com/HongjinZhu/sciml-pinn-benchmark.git
cd sciml-pinn-benchmark
```

All subsequent commands should be executed from the repository root.

### 3.2 Software Requirements

The project is implemented in Python using the following principal libraries:

- NumPy: Numerical computation and dataset generation.
- PyTorch: Neural network implementation, optimization, and automatic differentiation.
- Matplotlib: Scientific visualization and experimental comparisons.

### 3.3 Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment.

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

### 3.4 Install Dependencies

```bash
pip install -r requirements.txt
```

The Python version and installed dependencies can be recorded using:

```bash
python --version
pip freeze
```

The dependency versions are not explicitly pinned in `requirements.txt`. Numerical results may therefore vary across software versions and hardware platforms.

### 3.5 Hardware Requirements

The training scripts automatically select an available computational device, including CUDA, Apple MPS, or CPU.

The saved experiments were conducted using the following devices:

| Model | Training Devices |
| --- | --- |
| Standard NN | CPU and Apple MPS |
| NN + IC/BC | CPU and CUDA |
| PINN | CUDA and Apple MPS |

Refer to the individual metrics files for the actual training device.

GPU acceleration is recommended for PINN training because computing PDE residuals requires automatic differentiation.

Training and inference times should be interpreted as descriptive measurements rather than controlled hardware-independent comparisons.

---

## 4. Benchmark and Dataset Generation

### 4.1 Governing Equation

The benchmark uses the one-dimensional heat equation:

```math
\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}
```

where:

- `u(x,t)` represents temperature.
- `x` represents spatial position.
- `t` represents time.
- `α` represents thermal diffusivity.

The spatial and temporal domains are:

```math
x \in [0,1], \qquad t \in [0,1]
```

The true thermal diffusivity is:

```math
\alpha = 0.1
```

The initial condition is:

```math
u(x,0) = \sin(\pi x)
```

The boundary conditions are:

```math
u(0,t) = u(1,t) = 0
```

The analytical solution is:

```math
u(x,t) = e^{-\alpha\pi^2t}\sin(\pi x)
```

The analytical solution provides the ground-truth temperatures used for dataset generation and model evaluation.

### 4.2 Generate the Dataset

No external dataset is required.

Run:

```bash
python generate_data.py
```

The script generates:

- `data/heat1d_alpha0.1_seed0.npz`
- `figures/reference_profiles.png`

The script also verifies the initial condition, boundary conditions, temperature decay, and dataset partitioning.

### 4.3 Default Dataset Configuration

| Parameter | Value |
| --- | --- |
| Spatial domain | [0, 1] |
| Temporal domain | [0, 1] |
| Spatial grid points | 100 |
| Temporal grid points | 100 |
| Total reference samples | 10,000 |
| Thermal diffusivity | 0.1 |
| Dataset random seed | 0 |
| Default labeled observations | 100 |
| Number of fixed sensors | 5 |
| Default observations per sensor | 20 |

### 4.4 Dataset Splits

| Dataset Component | Number of Samples |
| --- | ---: |
| Total reference samples | 10,000 |
| Training pool | 7,000 |
| Validation set | 1,000 |
| Random test set | 1,000 |
| Spatial test set | 1,000 |

The spatial test set contains all 100 temporal observations at 10 held-out interior spatial locations.

These locations are excluded from labeled training observations, allowing the models to be evaluated on spatial generalization.

The same validation and test sets are used across the matched experiments.

---

## 5. Training Data Configurations

### 5.1 Random Sampling

Labeled temperature observations are selected from the shared training pool.

The following observation budgets are evaluated:

- 50 observations.
- 100 observations.
- 500 observations.
- 1,000 observations.

The training pool is shuffled using a fixed seed. Smaller observation sets are nested within larger observation sets.

### 5.2 Fixed-Sensor Sampling

Temperature observations are collected at five fixed spatial locations over multiple time steps.

The approximate sensor locations are:

- x = 0.16
- x = 0.33
- x = 0.49
- x = 0.67
- x = 0.83

The completed fixed-sensor observation budgets are:

| Total Observations | Observations per Sensor |
| --- | ---: |
| 50 | 10 |
| 100 | 20 |

Sensor observations are selected from the shared training pool and do not overlap with the held-out spatial test locations.

### 5.3 Noisy Observations

The dataset contains fixed Gaussian noise values that can be applied to labeled training observations.

The noise level is defined relative to the standard deviation of the analytical temperature field.

The following noise configurations are evaluated using 100 fixed-sensor observations:

| Noise Level | Approximate Noise Standard Deviation |
| --- | ---: |
| 0% | 0 |
| 5% | 0.0118 |
| 10% | 0.0236 |

All matched models use the same labeled observation indices and noise realizations.

Noise is applied only to training observations. Validation and test evaluations use the clean analytical solution.

---

## 6. Model Architecture and Training Configuration

All model variants use the same multilayer perceptron architecture, initialization strategy, and optimizer schedule.

### 6.1 Shared Architecture and Optimization

| Parameter | Value |
| --- | --- |
| Input features | Spatial position x and time t |
| Output | Predicted temperature |
| Hidden layers | 4 |
| Neurons per hidden layer | 50 |
| Hidden activation function | Tanh |
| Output activation | Linear |
| Weight initialization | Xavier normal |
| Bias initialization | Zero |
| Primary optimizer | Adam |
| Initial learning rate | 0.001 |
| Adam training steps | 20,000 |
| Learning-rate scheduler | StepLR |
| Learning-rate decay factor | 0.5 |
| Learning-rate decay interval | 5,000 Adam steps |
| Fine-tuning optimizer | L-BFGS |
| Maximum L-BFGS iterations | 500 |
| L-BFGS line search | Strong Wolfe |
| Model random seed | 0 |

The L-BFGS fine-tuning stage is retained only when it does not worsen the training objective.

### 6.2 Model Training Objectives

#### Standard Neural Network

The standard NN minimizes the mean squared error between predicted temperatures and labeled observations.

```math
\mathcal{L}_{\mathrm{NN}} = \mathcal{L}_{\mathrm{data}}
```

#### Neural Network with Initial and Boundary Conditions

The NN + IC/BC model additionally incorporates initial and boundary condition penalties.

```math
\mathcal{L}_{\mathrm{NN+IC/BC}} = \mathcal{L}_{\mathrm{data}} + \mathcal{L}_{\mathrm{IC}} + \mathcal{L}_{\mathrm{BC}}
```

This model does not incorporate the PDE residual loss.

#### Physics-Informed Neural Network

The supervised PINN incorporates the governing PDE residual together with the data, initial condition, and boundary condition losses.

```math
\mathcal{L}_{\mathrm{PINN}} = \lambda_{\mathrm{data}}\mathcal{L}_{\mathrm{data}} + \lambda_{\mathrm{PDE}}\mathcal{L}_{\mathrm{PDE}} + \lambda_{\mathrm{IC}}\mathcal{L}_{\mathrm{IC}} + \lambda_{\mathrm{BC}}\mathcal{L}_{\mathrm{BC}}
```

The PDE residual is defined as:

```math
r(x,t) = \frac{\partial \hat{u}}{\partial t} - \alpha \frac{\partial^2 \hat{u}}{\partial x^2}
```

Automatic differentiation is used to calculate the derivatives required by the governing equation.

#### Physics-Only PINN

The physics-only PINN excludes the labeled data loss.

```math
\mathcal{L}_{\mathrm{physics-only}} = \lambda_{\mathrm{PDE}}\mathcal{L}_{\mathrm{PDE}} + \lambda_{\mathrm{IC}}\mathcal{L}_{\mathrm{IC}} + \lambda_{\mathrm{BC}}\mathcal{L}_{\mathrm{BC}}
```

All active loss weights are set to 1.0 in the baseline experiments. The sensitivity experiments vary the data-loss weight or the thermal diffusivity used in the PDE residual.

### 6.3 Physics Constraint Configuration

| Parameter | Value |
| --- | --- |
| Interior collocation points | 10,000 |
| Initial condition points | 200 |
| Boundary condition points | 200 per boundary |
| Resampling interval | 500 Adam steps |
| Default data-loss weight | 1.0 |
| Default PDE-loss weight | 1.0 |
| Default initial condition loss weight | 1.0 |
| Default boundary condition loss weight | 1.0 |

The NN + IC/BC model uses the initial and boundary condition constraints without the PDE residual.

The types and counts of initial and boundary constraints match those used by the PINN, although the sampled coordinates need not be identical.

---

## 7. Reproducing the Core Experiments

Use a separate working copy of the repository when retraining models to avoid overwriting the committed experimental artifacts.

### 7.1 Training Pipeline Checks

The standard NN provides a sanity check that verifies whether the model can learn a small set of observations.

```bash
python train_nn.py --sanity-check
```

A shorter PINN training configuration is available to verify the PINN training pipeline.

```bash
python train_pinn.py --quick --name pinn_smoke_test --out-dir smoke_results
```

The quick configuration uses 2,000 Adam steps and a maximum of 100 L-BFGS iterations.

These checks are intended for pipeline validation and are not included in the final experimental results.

### 7.2 Standard Neural Network

#### Random Sampling

```bash
python train_nn.py --pattern random --n-train 50
python train_nn.py --pattern random --n-train 100
python train_nn.py --pattern random --n-train 500
python train_nn.py --pattern random --n-train 1000
```

#### Fixed-Sensor Sampling

```bash
python train_nn.py --pattern sensor --n-train 50
python train_nn.py --pattern sensor --n-train 100
```

#### Noisy Observations

```bash
python train_nn.py --pattern sensor --n-train 100 --noise 0.05
python train_nn.py --pattern sensor --n-train 100 --noise 0.1
```

These commands reproduce the eight standard NN configurations.

### 7.3 NN + IC/BC Ablation Experiments

The `--ic-bc` flag adds initial and boundary condition penalties without introducing the PDE residual loss.

#### Random Sampling

```bash
python train_nn.py --pattern random --n-train 50 --ic-bc
python train_nn.py --pattern random --n-train 100 --ic-bc
python train_nn.py --pattern random --n-train 500 --ic-bc
python train_nn.py --pattern random --n-train 1000 --ic-bc
```

#### Fixed-Sensor Sampling

```bash
python train_nn.py --pattern sensor --n-train 50 --ic-bc
python train_nn.py --pattern sensor --n-train 100 --ic-bc
```

#### Noisy Observations

```bash
python train_nn.py --pattern sensor --n-train 100 --noise 0.05 --ic-bc
python train_nn.py --pattern sensor --n-train 100 --noise 0.1 --ic-bc
```

These commands reproduce the eight NN + IC/BC configurations.

The ablation experiments isolate the contribution of initial and boundary conditions from the additional PDE residual constraint.

The saved experiment names use the `nn_icbc_` prefix.

### 7.4 Supervised PINN Experiments

#### Random Sampling

```bash
python train_pinn.py --pattern random --n-train 50
python train_pinn.py --pattern random --n-train 100
python train_pinn.py --pattern random --n-train 500
python train_pinn.py --pattern random --n-train 1000
```

#### Fixed-Sensor Sampling

```bash
python train_pinn.py --pattern sensor --n-train 50
python train_pinn.py --pattern sensor --n-train 100
```

#### Noisy Observations

```bash
python train_pinn.py --pattern sensor --n-train 100 --noise 0.05
```

The PINN configuration with 10% noise and a unit data-loss weight is generated as part of the sensitivity experiments described in Section 8.

Its saved experiment name is:

```text
pinn_sensor_n100_noise10pct_lamdata1
```

Together, these experiments provide eight supervised PINN configurations for the core comparison.

### 7.5 Physics-Only PINN

The physics-only PINN is trained without labeled temperature observations.

```bash
python train_pinn.py --pattern sensor --n-train 100 --no-data
```

The training objective contains:

- PDE residual loss.
- Initial condition loss.
- Boundary condition loss.

The shared dataset is loaded for benchmark information and evaluation. However, labeled temperature observations do not contribute to the training loss.

Although the metrics file may record the number of loaded observations, the actual number of labeled observations used in the training objective is zero.

The default experiment name is:

```text
pinn_physics_only
```

### 7.6 Training Outputs

Training outputs are saved in the `results/` directory.

For example, a standard NN trained using 100 random observations produces:

```text
results/
├── nn_random_n100_model.pt
├── nn_random_n100_predictions.npz
└── nn_random_n100_metrics.json
```

A PINN trained using 100 random observations produces:

```text
results/
├── pinn_random_n100_model.pt
├── pinn_random_n100_predictions.npz
├── pinn_random_n100_metrics.json
└── pinn_random_n100_history.json
```

The saved artifacts include model checkpoints, predictions, experimental configurations, evaluation metrics, and PINN training histories.

Noisy experiments include `_noise5pct` or `_noise10pct` in their experiment names.

---

## 8. Reproducing PINN Sensitivity Experiments

The sensitivity experiments investigate the effect of incorrect physical assumptions and different data-loss weights.

All sensitivity experiments use 100 labeled observations and model random seed 0.

### 8.1 Thermal Diffusivity Misspecification

The analytical reference dataset retains the true thermal diffusivity of 0.1.

The thermal diffusivity used in the PINN training residual is deliberately varied.

| PDE Diffusivity | Relative to True Diffusivity |
| --- | --- |
| 0.05 | 0.5x |
| 0.08 | 0.8x |
| 0.09 | 0.9x |
| 0.10 | 1.0x |
| 0.11 | 1.1x |
| 0.12 | 1.2x |
| 0.20 | 2.0x |

Each value is evaluated using both random and fixed-sensor sampling.

This produces 14 saved runs, including two correctly specified baseline-configuration reruns and 12 additional distinct configurations.

The `--alpha-pde` argument changes the diffusivity used in the PDE residual without changing the analytical reference dataset.

Example:

```bash
python train_pinn.py --pattern sensor --n-train 100 --alpha-pde 0.11 --name pinn_sensor_n100_alphapde0.11
```

### 8.2 Data-Loss Weight and Noise Sensitivity

The following data-loss weights are evaluated:

- 0.1
- 1
- 10
- 100

Each weight is evaluated using 100 fixed-sensor observations at noise levels of 0%, 5%, and 10%.

The remaining loss weights are retained at 1.0.

This produces 12 saved runs, including nine additional distinct sensitivity configurations, two baseline-configuration reruns, and the unit-weight 10% noise PINN used in the core comparison.

Example:

```bash
python train_pinn.py --pattern sensor --n-train 100 --noise 0.05 --lam-data 10 --name pinn_sensor_n100_noise5pct_lamdata10
```

### 8.3 Combined Diffusivity and Data-Loss Weight Experiments

Two additional experiments investigate whether increasing the data-loss weight can compensate for incorrect physical assumptions.

The PDE diffusivity is set to 0.11, corresponding to a 10% overestimation of the true diffusivity.

The evaluated data-loss weights are 10 and 100.

```bash
python train_pinn.py --pattern sensor --n-train 100 --alpha-pde 0.11 --lam-data 10 --name pinn_misspec1.1x_sensor_n100_lamdata10

python train_pinn.py --pattern sensor --n-train 100 --alpha-pde 0.11 --lam-data 100 --name pinn_misspec1.1x_sensor_n100_lamdata100
```

### 8.4 Reproducing All Saved Sensitivity Runs

The following Python script reproduces all 28 saved sensitivity runs using their experiment naming conventions.

Save the script as `reproduce_sensitivity.py` in the repository root.

```python
import subprocess
import sys


def run(*args):
    subprocess.run(
        [sys.executable, "train_pinn.py", *args],
        check=True
    )


# Thermal diffusivity sensitivity: 14 saved runs.
# The true reference diffusivity remains 0.1.

for pattern in ("random", "sensor"):
    for alpha in (0.05, 0.08, 0.09, 0.1, 0.11, 0.12, 0.2):
        run(
            "--pattern", pattern,
            "--n-train", "100",
            "--alpha-pde", str(alpha),
            "--name", f"pinn_{pattern}_n100_alphapde{alpha:g}"
        )


# Data-loss weight and noise sensitivity: 12 saved runs.

for noise in (0, 0.05, 0.1):
    tag = f"_noise{noise * 100:g}pct" if noise else ""

    for weight in (0.1, 1, 10, 100):
        run(
            "--pattern", "sensor",
            "--n-train", "100",
            "--noise", str(noise),
            "--lam-data", str(weight),
            "--name", f"pinn_sensor_n100{tag}_lamdata{weight:g}"
        )


# Combined diffusivity and data-loss weight: 2 saved runs.

for weight in (10, 100):
    run(
        "--pattern", "sensor",
        "--n-train", "100",
        "--alpha-pde", "0.11",
        "--lam-data", str(weight),
        "--name", f"pinn_misspec1.1x_sensor_n100_lamdata{weight}"
    )
```

Execute:

```bash
python reproduce_sensitivity.py
```

These are full training experiments and may require substantial computational resources.

The 28 saved sensitivity runs include:

- 23 additional distinct experimental configurations.
- Four baseline-configuration reruns.
- One unit-weight 10% noise PINN used in the core comparison.

Baseline-configuration reruns are not independent random-seed trials.

---

## 9. Experimental Design and Inventory

### 9.1 Core Experimental Comparison

The core comparison evaluates three supervised model variants across eight experimental scenarios, together with a physics-only PINN baseline.

| Sampling Pattern | Labeled Observations | Noise | NN | NN + IC/BC | PINN |
| --- | ---: | ---: | --- | --- | --- |
| Random | 50 | 0% | Yes | Yes | Yes |
| Random | 100 | 0% | Yes | Yes | Yes |
| Random | 500 | 0% | Yes | Yes | Yes |
| Random | 1,000 | 0% | Yes | Yes | Yes |
| Fixed sensor | 50 | 0% | Yes | Yes | Yes |
| Fixed sensor | 100 | 0% | Yes | Yes | Yes |
| Fixed sensor | 100 | 5% | Yes | Yes | Yes |
| Fixed sensor | 100 | 10% | Yes | Yes | Yes |
| Physics-only | 0 | N/A | — | — | Yes |

The core comparison contains 24 supervised configurations and one physics-only baseline.

### 9.2 Additional Distinct Sensitivity Configurations

| Experiment Category | Count |
| --- | ---: |
| Thermal diffusivity misspecification | 12 |
| Data-loss weight and noise sensitivity | 9 |
| Combined diffusivity and data-loss weighting | 2 |
| Total additional configurations | 23 |

### 9.3 Complete Experiment Inventory

| Experiment Category | Count |
| --- | ---: |
| Core experimental configurations | 25 |
| Additional distinct sensitivity configurations | 23 |
| Total distinct experimental configurations | 48 |
| Baseline-configuration reruns | 4 |
| Total saved training metrics files | 52 |

The 52 saved training metrics files consist of:

| Model Category | Saved Metrics Files |
| --- | ---: |
| Standard NN | 8 |
| NN + IC/BC | 8 |
| Supervised PINN | 35 |
| Physics-only PINN | 1 |
| Total | 52 |

The distinction between 48 experimental configurations and 52 saved metrics files accounts for baseline configurations repeated under different experiment names.

All experiments use one model random seed per configuration.

---

## 10. Evaluation Metrics

### 10.1 Prediction Accuracy

Relative L2 error measures the difference between the predicted temperatures and the analytical reference solution.

```math
\text{Relative L2 Error} = \frac{\|\hat{u}-u\|_2}{\|u\|_2}
```

Lower values indicate more accurate temperature predictions.

Relative L2 errors are stored as fractions in the metrics files. Multiply these values by 100 to express them as percentages.

### 10.2 Spatial Generalization

Spatial relative L2 error evaluates prediction accuracy at 10 held-out spatial locations across all 100 time steps.

These locations are excluded from labeled training observations.

### 10.3 Temporal Accuracy

Temporal relative L2 error measures prediction accuracy at each time step across the held-out spatial locations.

### 10.4 Physical Consistency

The PDE residual L2 norm measures how closely the predicted temperature field satisfies the governing heat equation.

Physical consistency is evaluated on the full reference grid containing 10,000 points.

Lower PDE residual values indicate stronger consistency with the governing equation.

The PDE residual L2 norm and root mean square (RMS) residual are different quantities.

For N evaluation points:

```math
\text{Residual RMS} = \frac{\text{Residual L2 Norm}}{\sqrt{N}}
```

For the 10,000-point reference grid, the L2 norm is 100 times the RMS residual.

For the diffusivity misspecification experiments, physical consistency is evaluated against the true governing equation using thermal diffusivity 0.1.

### 10.5 Computational Cost

Training and inference times are recorded in the saved experimental metrics.

However, the experiments use different training devices and inference workloads.

Therefore, these measurements are descriptive and should not be interpreted as controlled computational efficiency comparisons.

---

## 11. Reproducing Evaluation Results

The evaluation pipeline supports individual comparisons, standard batch evaluation, extended three-model comparisons, and sensitivity analysis.

The committed model checkpoints, predictions, and metrics can be used to regenerate the reported evaluation results without retraining all models.

### 11.1 Individual Experiment Evaluation

The following command evaluates the clean fixed-sensor experiment with 100 labeled observations, together with the physics-only reference.

```bash
python evaluation/evaluate.py --nn results/nn_sensor_n100_predictions.npz --pinn results/pinn_sensor_n100_predictions.npz --physics-only results/pinn_physics_only_predictions.npz --nn-model results/nn_sensor_n100_model.pt --out-dir results/evaluation/sensor_n100 --figures-dir figures/sensor_n100
```

The evaluation script generates:

- Random-test relative L2 error.
- Spatial-test relative L2 error.
- Temporal relative L2 error.
- Full-grid PDE residual measurements.
- Temperature and error heatmaps.
- Temporal and spatial generalization plots.
- CSV comparison results.

The NN checkpoint is required for reconstructing the full-grid temperature field and evaluating the NN PDE residual.

Expected outputs include:

```text
results/evaluation/sensor_n100/
└── comparison.csv

figures/sensor_n100/
├── temperature_heatmaps.png
├── temporal_accuracy.png
└── spatial_generalization.png
```

### 11.2 Batch Evaluation of Clean Experiments

```bash
python evaluation/batch_evaluate.py --results-dir results --out-dir results/evaluation_batch --figures-dir figures/evaluation_batch
```

The standard batch evaluation matches compatible NN and supervised PINN experiments.

By default, noisy observations, NN + IC/BC variants, sensitivity experiments, and smoke-test runs are excluded from standard matched comparisons.

The physics-only PINN is retained separately as a zero-label reference.

### 11.3 Batch Evaluation Including Noise

```bash
python evaluation/batch_evaluate.py --results-dir results --include-noise --out-dir results/evaluation_batch_noise --figures-dir figures/evaluation_batch_noise
```

This command includes both clean and noisy standard NN and supervised PINN experiments.

The expected evaluation counts for the documented artifact inventory are:

| Evaluation Component | Clean Only | Including Noise |
| --- | ---: | ---: |
| Discovered runs | 52 | 52 |
| Excluded runs | 40 | 37 |
| Eligible runs | 12 | 15 |
| Matched NN-PINN pairs | 6 | 7 |
| Unmatched eligible runs | 0 | 1 |

The standard NN experiment with 10% noise is unmatched in the standard batch evaluation because its corresponding PINN belongs to the data-loss weight sensitivity group.

The extended evaluation explicitly includes this PINN in the three-model comparison.

### 11.4 Supplementary Sensitivity Inventory

To include sensitivity experiments in a separate inventory, run:

```bash
python evaluation/batch_evaluate.py --results-dir results --include-noise --include-sensitivity --out-dir results/evaluation_batch_noise --figures-dir figures/evaluation_batch_noise
```

Sensitivity experiments are exported separately rather than included in the standard matched-pair comparison.

### 11.5 Batch Evaluation Outputs

| File | Description |
| --- | --- |
| `run_inventory.csv` | Discovered experiments and configurations |
| `matched_pairs.csv` | Compatible standard NN and PINN pairs |
| `unmatched_runs.csv` | Eligible experiments without matching counterparts |
| `core_comparison_with_physics_only.csv` | Matched models and the physics-only baseline |
| `physics_only_baseline.csv` | Physics-only reference results |
| `supplementary_sensitivity_experiments.csv` | Supplementary sensitivity inventory when requested |

Regenerate the batch evaluation outputs when necessary to ensure the inventory reflects the complete saved training artifact set.

### 11.6 Extended Three-Model Evaluation

The extended evaluation compares NN, NN + IC/BC, and PINN across the eight supervised scenarios and includes the physics-only reference.

Run the following command after the standard batch evaluation:

```bash
python evaluation/extended_evaluate.py
```

The script expects the `results/evaluation_batch/` directory to exist.

The primary comparison output is:

```text
results/evaluation_batch/three_model_comparison.csv
```

This file contains 25 comparison rows excluding the header:

- Eight standard NN entries.
- Eight NN + IC/BC entries.
- Eight supervised PINN entries.
- One physics-only PINN baseline.

The extended evaluation also calculates NN and NN + IC/BC PDE residual measurements using the saved model checkpoints.

### 11.7 Thermal Diffusivity Sensitivity Evaluation

```bash
python summarize_misspec.py
```

This script summarizes the thermal diffusivity misspecification experiments using the corresponding saved metrics files.

The generated visualization is:

```text
figures/misspecified_alpha.png
```

### 11.8 Data-Loss Weight and Noise Sensitivity Evaluation

```bash
python summarize_lamdata_noise.py
```

This script summarizes the relationship between observation noise, data-loss weighting, and model performance.

The generated visualization is:

```text
figures/lamdata_noise.png
```

---

## 12. Visualization Outputs

The evaluation and sensitivity scripts generate visualizations for prediction accuracy, spatial and temporal generalization, physical consistency, noise robustness, and model sensitivity.

| Visualization | Description |
| --- | --- |
| Temperature heatmaps | Analytical and predicted temperature distributions |
| Absolute error heatmaps | Prediction errors across space and time |
| Data-efficiency curves | Prediction error across observation budgets |
| Temporal accuracy plots | Prediction accuracy over time |
| Spatial generalization plots | Prediction errors at held-out locations |
| Three-model comparisons | Comparison of NN, NN + IC/BC, and PINN |
| Physical consistency plots | Comparison of PDE residual measurements |
| Noise robustness plots | Performance under noisy training observations |
| Diffusivity sensitivity plots | Effect of incorrect thermal diffusivity |
| Data-loss weight sensitivity plots | Effect of varying data-loss weights |

The extended evaluation and sensitivity scripts generate figures including:

```text
figures/
├── data_efficiency_three_models.png
├── physical_consistency_three_models.png
├── noise_robustness_three_models.png
├── temporal_accuracy_misspecified_alpha.png
├── misspecified_alpha.png
└── lamdata_noise.png
```

Shared color scales are used in temperature and error heatmaps to support consistent visual comparisons.

Logarithmic error axes are used in relevant temporal, spatial, and extended data-efficiency plots to display differences across multiple orders of magnitude.

Separate output directories should be used for different evaluation configurations to prevent overwriting previously generated results.

---

## 13. Reference Experimental Results

The following reference results correspond to the final project presentation and provide numerical targets for evaluation using the saved training artifacts.

### 13.1 Spatial Generalization and Noise Robustness

The following spatial relative L2 errors are reported for experiments using 100 fixed-sensor observations.

| Model | Clean | 5% Noise | 10% Noise |
| --- | ---: | ---: | ---: |
| Standard NN | 4.8657% | 14.0372% | 16.4856% |
| NN + IC/BC | 0.1051% | 0.7153% | 1.3355% |
| PINN | 0.0205% | 0.1476% | 0.2881% |

For the clean fixed-sensor benchmark, the standard NN spatial error is approximately 237 times the PINN spatial error.

The NN + IC/BC model demonstrates that initial and boundary condition constraints substantially improve prediction accuracy. Incorporating the PDE residual further improves accuracy.

### 13.2 Physics-Only PINN

| Model | Labeled Observations Used | Spatial Relative L2 Error |
| --- | ---: | ---: |
| Physics-only PINN | 0 | 0.0114% |

The physics-only result demonstrates the effectiveness of incorporating correct governing physics and known initial and boundary conditions when supervised temperature observations are unavailable.

This result applies to the selected benchmark with known physical information.

### 13.3 Physical Consistency

The following PDE residual L2 norms are reported for the clean fixed-sensor benchmark with 100 labeled observations and the physics-only reference.

| Model | PDE Residual L2 Norm |
| --- | ---: |
| Standard NN | 28.4434 |
| NN + IC/BC | 2.0836 |
| PINN | 0.0636 |
| Physics-only PINN | 0.0598 |

The supervised and physics-only PINN models achieve substantially stronger physical consistency than the standard NN.

### 13.4 Sensitivity Experiments

The sensitivity experiments demonstrate that PINN performance depends on the accuracy of the incorporated physical model and the relative weighting of data and physics constraints.

Incorrect thermal diffusivity can substantially increase prediction error.

Increasing the data-loss weight may help compensate for incorrect physical assumptions, but its effectiveness depends on the observation noise and the magnitude of physical-model error.

The complete sensitivity results are available in the saved metrics files and generated sensitivity visualizations.

All reported results correspond to single-seed experiments and should not be interpreted as statistical estimates across independent training runs.

---

## 14. Recommended Reproduction Workflow

Two approaches are available for reproducing the experiments.

### 14.1 Reproduce Results from Saved Training Artifacts

This approach is recommended for reproducing the reported comparisons and visualizations without repeating the complete training process.

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install the required dependencies.
4. Use the committed analytical dataset and saved training artifacts.
5. Execute the individual experiment evaluation.
6. Execute the clean and noise-inclusive batch evaluations.
7. Execute the extended three-model evaluation.
8. Execute the sensitivity summary scripts.
9. Review the generated CSV files, metrics, and visualizations.
10. Compare the evaluation results with the reference results in Section 13.

The primary evaluation commands are:

```bash
python evaluation/batch_evaluate.py --results-dir results --out-dir results/evaluation_batch --figures-dir figures/evaluation_batch

python evaluation/batch_evaluate.py --results-dir results --include-noise --out-dir results/evaluation_batch_noise --figures-dir figures/evaluation_batch_noise

python evaluation/extended_evaluate.py

python summarize_misspec.py

python summarize_lamdata_noise.py
```

### 14.2 Reproduce Training from Scratch

Full training reproduction should be performed using a separate working copy of the repository.

1. Complete the environment setup described in Section 3.
2. Generate the analytical dataset using Section 4.
3. Perform the optional training pipeline checks.
4. Train the standard NN models.
5. Train the NN + IC/BC models.
6. Train the supervised PINN models.
7. Train the physics-only PINN.
8. Execute the sensitivity experiments described in Section 8.
9. Regenerate the evaluation results using Section 11.
10. Compare the regenerated results with the reference results in Section 13.

Full training requires substantially more computational resources than evaluation using saved artifacts.

---

## 15. Reproducibility Considerations and Limitations

The following practices support consistent experimental reproduction:

- Use the same analytical reference dataset.
- Preserve the validation and test splits.
- Use identical labeled observation indices for matched experiments.
- Preserve the noise realizations.
- Maintain the documented model architecture and optimizer configuration.
- Record the dataset and model random seeds.
- Record the loss weights and PDE diffusivity.
- Preserve the repository revision and corresponding training artifacts.
- Record the software versions and computational hardware.
- Keep smoke-test artifacts separate from final experimental results.

The experimental benchmark has the following limitations:

1. The study uses a simplified one-dimensional heat equation with constant thermal diffusivity.

2. Temperature observations are generated analytically rather than collected from real-world sensors.

3. The baseline experiments assume that the governing equation, thermal diffusivity, initial conditions, and boundary conditions are known.

4. The diffusivity misspecification experiments investigate incorrect physical parameters, but other forms of incomplete or uncertain physics remain outside the benchmark.

5. The experiments use a single model random seed per configuration. Therefore, variability across independent training runs is not established.

6. Different computational devices and inference workloads prevent controlled runtime comparisons.

7. Exact dependency versions are not pinned, and numerical results may vary across software versions and hardware platforms.

8. Complete model retraining in a fresh environment and exact cross-device numerical reproducibility have not been independently established.

The evaluation pipeline has been tested using the saved training artifacts. The repository provides the analytical dataset, training scripts, model checkpoints, predictions, evaluation metrics, and visualization utilities required to reproduce the reported experimental comparisons.

Fixed random seeds, shared reference data, consistent evaluation splits, and documented training configurations support reproducibility. However, exact numerical identity across different computational environments is not guaranteed.
