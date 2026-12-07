# Reproducibility Guide

## 1. Overview

This guide describes how to reproduce the experiments conducted for the CISC889 project, "NN vs. PINN for the 1D Heat Equation."

The project compares a standard Neural Network (NN) and a Physics-Informed Neural Network (PINN) under different amounts and spatial distributions of labeled temperature observations.

The experiments include four model variants:

- Standard Neural Network (NN).
- Neural Network with initial and boundary condition constraints (NN + IC/BC).
- Physics-Informed Neural Network (PINN).
- Physics-only PINN without labeled temperature observations.

All models use the shared analytical reference dataset and common evaluation splits to support consistent comparisons.

The original benchmark comprises 17 runs. The final integrated repository expands it to 52 saved training metrics files: eight standard NN, eight NN + IC/BC, 35 supervised PINN, and one physics-only PINN.

The extended experiments examine noise robustness, initial and boundary condition constraints across label budgets, thermal diffusivity misspecification, and data-loss weight sensitivity.

The final three-model comparison contains eight supervised scenarios (24 rows) and one physics-only baseline. Sensitivity runs and same-configuration reruns are reported separately.

For additional research background, motivation, and literature review, see [Research Background](research_background.md).

## 2. Repository Structure

The principal repository files and documentation are organized as follows. Individual training artifacts are omitted for brevity.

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
│   └── [training metrics, checkpoints, predictions and histories]
├── generate_data.py
├── train_nn.py
├── train_pinn.py
├── summarize_lamdata_noise.py
├── summarize_misspec.py
├── requirements.txt
└── README.md
```

The `docs/` directory contains the project documentation to be included in the final submission.

| File or Directory | Description |
| --- | --- |
| `data/` | Shared reference dataset and evaluation splits |
| `docs/` | Research background and reproducibility documentation |
| `evaluation/` | Individual, batch, and extended evaluation utilities |
| `figures/` | Reference and experimental visualizations |
| `results/` | Saved training artifacts and evaluation outputs |
| `generate_data.py` | Generates and verifies the analytical dataset |
| `train_nn.py` | Trains standard NN and NN + IC/BC variants |
| `train_pinn.py` | Trains supervised, physics-only, and sensitivity PINN variants |
| `evaluation/evaluate.py` | Individual matched experiment evaluation |
| `evaluation/batch_evaluate.py` | Standard matched evaluation and supplementary sensitivity inventory |
| `evaluation/extended_evaluate.py` | Three-model comparisons and extended visualizations |
| `evaluation/metrics.py` | Evaluation metric implementations |
| `evaluation/plots.py` | Visualization utilities |
| `summarize_misspec.py` | Thermal diffusivity sensitivity analysis |
| `summarize_lamdata_noise.py` | Data-loss weight and noise sensitivity analysis |
| `requirements.txt` | Required Python libraries |
| `README.md` | Main project overview and execution instructions |

## 3. Environment Setup

Clone the GitHub repository and navigate to the project directory:

```bash
git clone https://github.com/HongjinZhu/sciml-pinn-benchmark.git
cd sciml-pinn-benchmark
```

All subsequent commands should be executed from the repository root.

### 3.1 Software Requirements

The project is implemented in Python using the following libraries:

- NumPy: Numerical operations and dataset generation.
- PyTorch: Neural network implementation, training, and automatic differentiation.
- Matplotlib: Visualization of temperatures, prediction errors, and model performance.

### 3.2 Create a Virtual Environment

From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

### 3.3 Install Dependencies

```bash
pip install -r requirements.txt
```

The requirements file specifies the required Python libraries but does not pin exact dependency versions. Consequently, numerical results may vary across software versions and hardware platforms.

The following commands can be used to record the Python version and installed dependencies:

```bash
python --version
pip freeze
```

The training scripts automatically select CUDA, MPS, or CPU depending on hardware availability.

The original standard NN experiments were executed using CPU, while the original PINN experiments were executed using CUDA.

The extended experiments also use Apple MPS and CUDA. The saved metrics report the following training devices:

- Standard NN: CPU and MPS.
- NN + IC/BC: CPU and CUDA.
- PINN: CUDA and MPS.

Refer to the individual experiment metrics files for the actual training device.

## 4. Dataset Generation

The dataset is generated using the analytical solution of the one-dimensional heat equation.

No external dataset is required.

Run the following command from the repository root:

```bash
python generate_data.py
```

### 4.1 Default Dataset Configuration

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
| Observations per sensor | 20 |

### 4.2 Dataset Outputs

The data generation script produces:

- `data/heat1d_alpha0.1_seed0.npz`
- `figures/reference_profiles.png`

The dataset contains spatial and temporal coordinates, analytical temperature values, thermal diffusivity, random seed, training indices, validation indices, test indices, and noise information.

The script also verifies the initial condition, boundary conditions, temperature decay, and dataset partitioning.

### 4.3 Dataset Splits

| Dataset Component | Number of Samples |
| --- | ---: |
| Total reference samples | 10,000 |
| Training pool | 7,000 |
| Validation set | 1,000 |
| Random test set | 1,000 |
| Spatial test set | 1,000 |

The spatial test set contains all temporal observations at 10 held-out interior spatial locations.

These locations are excluded from labeled training data, allowing the models to be evaluated on spatial generalization.

The same validation and test sets are used across random and fixed-sensor experiments.

## 5. Training Data Configurations

### 5.1 Random Sampling

Labeled observations are selected from the shared training pool.

The completed random observation budgets are:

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

| Labeled Observations | Observations per Sensor |
| --- | --- |
| 50 | 10 |
| 100 | 20 |

The sensor observations are selected from the shared training pool and do not overlap with held-out spatial locations.

Larger fixed-sensor budgets require changes to the dataset generation configuration and must respect the available training points at each sensor.

### 5.3 Noisy Observations

The dataset stores fixed Gaussian noise values that can be applied to the labeled training observations.

A noise level of 0.05 represents Gaussian noise scaled by 5% of the standard deviation of the reference temperature field.

For the default dataset, the standard deviation of the reference temperature field is approximately 0.2364. Therefore, the Gaussian noise standard deviation at the 5% noise level is approximately 0.0118.

The completed noisy experiments use 100 labeled observations collected from five fixed sensors.

The extended benchmark includes the following noise configurations:

| Noise Level | Approximate Noise Standard Deviation |
| --- | --- |
| 0% | 0 |
| 5% | 0.0118 |
| 10% | 0.0236 |

The data-loss weight sensitivity experiments also evaluate clean, 5%, and 10% noisy observations.

All models use the same training indices and noise values when configured with matching parameters.

Validation and test evaluation always use the clean analytical solution.

## 6. Standard Neural Network Training

The standard NN uses a multilayer perceptron to predict temperature from spatial and temporal coordinates.

The model is trained by minimizing mean squared error between predicted temperatures and labeled training observations.

The NN implementation uses the same network architecture, initialization strategy, and optimizer schedule as the PINN.

### 6.1 Default Training Configuration

| Parameter | Value |
| --- | --- |
| Input features | Spatial coordinate x and time t |
| Output | Predicted temperature |
| Hidden layers | 4 |
| Neurons per hidden layer | 50 |
| Activation function | Tanh |
| Initialization | Xavier normal weights and zero biases |
| Primary optimizer | Adam |
| Initial learning rate | 0.001 |
| Adam training steps | 20,000 |
| Learning-rate scheduler | StepLR |
| Learning-rate decay factor | 0.5 |
| Learning-rate decay interval | 5,000 Adam steps |
| Fine-tuning optimizer | L-BFGS |
| Maximum L-BFGS iterations | 500 |
| Loss function | Mean squared error |
| Model random seed | 0 |
| Training device | Automatically selected |

The L-BFGS fine-tuning stage is retained only when it does not worsen the training objective.

The original standard NN runs used CPU. Extended standard NN and IC/BC experiments also use MPS or CUDA, as recorded in the metrics files.

### 6.2 Sanity Check

Before training, verify that the model can memorize a small set of eight observations.

```bash
python train_nn.py --sanity-check
```

This check is intended to verify the basic learning capability of the network before running the full experiments.

### 6.3 Random Observation Experiments

```bash
python train_nn.py --pattern random --n-train 50
python train_nn.py --pattern random --n-train 100
python train_nn.py --pattern random --n-train 500
python train_nn.py --pattern random --n-train 1000
```

### 6.4 Fixed-Sensor Experiments

```bash
python train_nn.py --pattern sensor --n-train 50
python train_nn.py --pattern sensor --n-train 100
```

### 6.5 Noisy Observation Experiments

```bash
python train_nn.py --pattern sensor --n-train 100 --noise 0.05
python train_nn.py --pattern sensor --n-train 100 --noise 0.1
```

### 6.6 NN + IC/BC Ablation Experiments

The optional `--ic-bc` flag adds initial and boundary condition penalties to the standard NN data loss without introducing the PDE residual loss.

The additional constraints use the following configuration:

| Parameter | Value |
| --- | --- |
| Boundary points | 200 per boundary |
| Initial condition points | 200 |
| Resampling interval | 500 steps |
| Initial condition loss weight | 1.0 |
| Boundary condition loss weight | 1.0 |
| PDE residual loss | Not included |

The types and counts of initial and boundary constraints match those used by the PINN, although the sampled coordinates need not be identical.

The completed random observation ablation experiments can be reproduced using:

```bash
python train_nn.py --pattern random --n-train 50 --ic-bc
python train_nn.py --pattern random --n-train 100 --ic-bc
python train_nn.py --pattern random --n-train 500 --ic-bc
python train_nn.py --pattern random --n-train 1000 --ic-bc
```

The fixed-sensor ablation experiments can be reproduced using:

```bash
python train_nn.py --pattern sensor --n-train 50 --ic-bc
python train_nn.py --pattern sensor --n-train 100 --ic-bc
```

The noisy ablation experiments can be reproduced using:

```bash
python train_nn.py --pattern sensor --n-train 100 --noise 0.05 --ic-bc
python train_nn.py --pattern sensor --n-train 100 --noise 0.1 --ic-bc
```

These experiments help investigate the contribution of initial and boundary conditions separately from the additional PDE residual constraint.

The output files use the `nn_icbc_` prefix.

### 6.7 Training Outputs

The NN training script saves model checkpoints, prediction arrays, and evaluation metrics in the `results/` directory.

For example, the random experiment with 100 observations produces:

```text
results/
├── nn_random_n100_model.pt
├── nn_random_n100_predictions.npz
└── nn_random_n100_metrics.json
```

The clean NN + IC/BC experiment produces:

```text
results/
├── nn_icbc_sensor_n100_model.pt
├── nn_icbc_sensor_n100_predictions.npz
└── nn_icbc_sensor_n100_metrics.json
```

Noisy experiments include `_noise5pct` or `_noise10pct` in their experiment names.

The metrics files record training configuration, prediction errors, training time, inference time, and validation performance.

## 7. Physics-Informed Neural Network Training

The PINN uses a multilayer perceptron with additional physics-based constraints derived from the heat equation.

The total training loss includes:

- Data loss.
- PDE residual loss.
- Boundary condition loss.
- Initial condition loss.

Automatic differentiation is used to calculate the derivatives required by the governing equation.

### 7.1 Default Training Configuration

| Parameter | Value |
| --- | --- |
| Input features | Spatial coordinate x and time t |
| Output | Predicted temperature |
| Hidden layers | 4 |
| Neurons per hidden layer | 50 |
| Activation function | Tanh |
| Initialization | Xavier normal weights and zero biases |
| Primary optimizer | Adam |
| Initial learning rate | 0.001 |
| Adam training steps | 20,000 |
| Learning-rate scheduler | StepLR |
| Learning-rate decay factor | 0.5 |
| Learning-rate decay interval | 5,000 Adam steps |
| Fine-tuning optimizer | L-BFGS |
| Maximum L-BFGS iterations | 500 |
| Interior collocation points | 10,000 |
| Boundary points | 200 per boundary |
| Initial condition points | 200 |
| Resampling interval | 500 steps |
| Data loss weight | 1.0 |
| PDE loss weight | 1.0 |
| Boundary loss weight | 1.0 |
| Initial condition loss weight | 1.0 |
| Model random seed | 0 |
| Training device | Automatically selected |

The NN and PINN share the same architecture, initialization strategy, and optimizer schedule.

The main differences are their training objectives and the additional physics-based sampling used by the PINN.

The original PINN experiments used CUDA. Extended PINN experiments use CUDA or Apple MPS, as recorded in the metrics files.

### 7.2 Quick Training Check

A shorter training configuration is available to check whether the PINN training pipeline runs successfully.

```bash
python train_pinn.py --quick --name pinn_smoke_test
```

This configuration uses 2,000 Adam steps and a maximum of 100 L-BFGS iterations.

It is intended for testing the pipeline rather than reporting final experimental results.

The separate experiment name prevents the quick training outputs from overwriting the full training results.

To keep smoke-test artifacts outside the final experiment inventory, use:

```bash
python train_pinn.py --quick --name pinn_smoke_test --out-dir smoke_results
```

### 7.3 Random Observation Experiments

```bash
python train_pinn.py --pattern random --n-train 50
python train_pinn.py --pattern random --n-train 100
python train_pinn.py --pattern random --n-train 500
python train_pinn.py --pattern random --n-train 1000
```

### 7.4 Fixed-Sensor Experiments

```bash
python train_pinn.py --pattern sensor --n-train 50
python train_pinn.py --pattern sensor --n-train 100
```

### 7.5 Noisy Observation Experiment

```bash
python train_pinn.py --pattern sensor --n-train 100 --noise 0.05
```

The 10% noise PINN used in the extended three-model comparison is generated as part of the data-loss weight sensitivity experiments described in Section 7.8.

### 7.6 Physics-Only Experiment

The PINN also supports training without using labeled temperature observations in the training loss.

```bash
python train_pinn.py --no-data
```

The physics-only experiment uses:

- PDE residual loss.
- Initial condition loss.
- Boundary condition loss.

The data loss is excluded.

The shared dataset is still loaded to provide benchmark information and evaluation data. However, labeled temperature observations do not contribute to the training objective.

Although the metrics file may record the number of loaded observations, the actual number of labeled observations used in the physics-only training loss is zero.

This experiment investigates the contribution of known physical constraints without supervised temperature measurements.

The default experiment name is `pinn_physics_only`.

### 7.7 Training Outputs

For the random experiment with 100 labeled observations, the PINN training script produces:

```text
results/
├── pinn_random_n100_model.pt
├── pinn_random_n100_predictions.npz
├── pinn_random_n100_metrics.json
└── pinn_random_n100_history.json
```

The output files contain the trained model, predictions, evaluation metrics, and training loss history.

### 7.8 Extended PINN Sensitivity Experiments

The extended experiments investigate the sensitivity of the PINN to incorrect physical parameters, observation noise, and changes in the relative weighting of the data loss.

#### 7.8.1 Thermal Diffusivity Misspecification

The true thermal diffusivity of the analytical reference dataset remains 0.1.

The following diffusivity values are used in the PINN training residual:

| PDE Diffusivity | Relative to True Diffusivity |
| --- | --- |
| 0.05 | 0.5x |
| 0.08 | 0.8x |
| 0.09 | 0.9x |
| 0.10 | 1.0x |
| 0.11 | 1.1x |
| 0.12 | 1.2x |
| 0.20 | 2.0x |

Each configuration is evaluated using 100 labeled observations under both random and fixed-sensor sampling.

This produces 14 saved diffusivity sensitivity runs.

The `--alpha-pde` argument changes the thermal diffusivity used in the PINN training residual without changing the analytical reference dataset.

For example:

```bash
python train_pinn.py --pattern sensor --n-train 100 --alpha-pde 0.11 --name pinn_sensor_n100_alphapde0.11
```

The 0.1 diffusivity configurations represent correctly specified physics within the sensitivity study.

#### 7.8.2 Data-Loss Weight and Noise Sensitivity

The data-loss weight sensitivity experiments investigate the balance between supervised observations and physics-based constraints.

The following data-loss weights are evaluated:

- 0.1
- 1
- 10
- 100

Each weight is evaluated using 100 fixed-sensor observations at the following noise levels:

- 0%.
- 5%.
- 10%.

The remaining loss weights are retained at 1.0.

This produces 12 saved data-loss weight and noise sensitivity runs.

For example:

```bash
python train_pinn.py --pattern sensor --n-train 100 --noise 0.05 --lam-data 10 --name pinn_sensor_n100_noise5pct_lamdata10
```

The PINN used in the 10% noise three-model comparison is:

```text
pinn_sensor_n100_noise10pct_lamdata1
```

This configuration uses a unit data-loss weight and is reused from the sensitivity experiments.

#### 7.8.3 Combined Diffusivity and Data-Loss Weight Experiments

Two additional experiments investigate whether increasing the data-loss weight can compensate for misspecified physics.

The PDE diffusivity is set to 0.11, corresponding to a 10% overestimation of the true diffusivity.

The evaluated data-loss weights are 10 and 100.

```bash
python train_pinn.py --pattern sensor --n-train 100 --alpha-pde 0.11 --lam-data 10 --name pinn_misspec1.1x_sensor_n100_lamdata10
python train_pinn.py --pattern sensor --n-train 100 --alpha-pde 0.11 --lam-data 100 --name pinn_misspec1.1x_sensor_n100_lamdata100
```

#### 7.8.4 Reproducing All Sensitivity Experiments

The following Python snippet launches all 28 additional PINN sensitivity configurations using their saved experiment naming conventions.

Save the snippet as `reproduce_sensitivity.py` in the repository root.

```python
import subprocess
import sys


def run(*args):
    subprocess.run(
        [sys.executable, "train_pinn.py", *args],
        check=True
    )


# 14 thermal diffusivity sensitivity runs.
# The true reference diffusivity remains 0.1.

for pattern in ("random", "sensor"):
    for alpha in (0.05, 0.08, 0.09, 0.1, 0.11, 0.12, 0.2):
        run(
            "--pattern", pattern,
            "--n-train", "100",
            "--alpha-pde", str(alpha),
            "--name", f"pinn_{pattern}_n100_alphapde{alpha:g}"
        )


# 12 data-loss weight and noise sensitivity runs.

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


# 2 combined diffusivity and data-loss weight experiments.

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

Use a separate working copy of the repository to prevent overwriting the committed experimental artifacts.

The expected artifact directory for the evaluation and summary scripts is `results/`.

The sensitivity configurations using the correct diffusivity or unit data-loss weight may repeat baseline configurations under different experiment names. They should not be interpreted as independent random-seed trials.

The training commands use automatic device selection rather than enforcing the original training hardware.

The 10% noise PINN is generated by the data-loss weight sweep and should not be counted again as an additional saved experiment.

## 8. Experimental Comparison

The original 17-run benchmark was extended to support comparisons among three supervised model variants across eight experimental scenarios, together with a physics-only baseline and additional sensitivity studies.

### 8.1 Primary Three-Model Comparison

| Sampling Pattern | Labeled Observations | Noise | Standard NN | NN + IC/BC | PINN |
| --- | ---: | ---: | --- | --- | --- |
| Random | 50 | 0% | Yes | Yes | Yes |
| Random | 100 | 0% | Yes | Yes | Yes |
| Random | 500 | 0% | Yes | Yes | Yes |
| Random | 1,000 | 0% | Yes | Yes | Yes |
| Fixed sensor | 50 | 0% | Yes | Yes | Yes |
| Fixed sensor | 100 | 0% | Yes | Yes | Yes |
| Fixed sensor | 100 | 5% | Yes | Yes | Yes |
| Fixed sensor | 100 | 10% | Yes | Yes | Yes |
| Physics-only | 0 | 0% | - | - | Yes |

The extended comparison includes 24 supervised model entries and one physics-only reference, producing 25 comparison rows.

The 10% noise PINN is reused from the unit data-loss weight sensitivity experiment.

### 8.2 Complete Experiment Inventory

The final integrated repository contains 52 saved training metrics files.

| Experiment Category | Count |
| --- | ---: |
| Standard NN | 8 |
| NN + IC/BC | 8 |
| Original supervised PINN | 7 |
| Physics-only PINN | 1 |
| Thermal diffusivity sensitivity PINN | 14 |
| Data-loss weight and noise sensitivity PINN | 12 |
| Combined diffusivity and data-loss weight PINN | 2 |
| **Total** | **52** |

The 52 saved metrics files include:

- Eight standard NN runs.
- Eight NN + IC/BC runs.
- Thirty-five supervised PINN runs.
- One physics-only PINN run.

The sensitivity experiments are analyzed separately from the standard matched comparisons.

All saved configurations use the analytical reference dataset with true diffusivity 0.1 and model random seed 0.

The diffusivity misspecification experiments deliberately vary the PDE coefficient used during training.

## 9. Evaluation Metrics

The evaluation utilities are located in the `evaluation/` directory.

| Metric | Purpose |
| --- | --- |
| Relative L2 error | Measures prediction accuracy against the analytical solution |
| Temporal relative L2 error | Measures prediction accuracy at individual time steps |
| Spatial generalization error | Measures accuracy at held-out spatial locations |
| PDE residual L2 norm | Measures physical consistency with the governing equation |
| Training time | Measures computational cost during training |
| Inference time | Measures computational cost during prediction |

### 9.1 Prediction Accuracy

Relative L2 error is used as the primary prediction accuracy metric.

Relative L2 error = ||u_pred - u_true||₂ / ||u_true||₂

Lower values indicate predictions that are closer to the analytical reference solution.

Relative L2 errors are stored as fractions in the metrics files. Multiply these values by 100 to express the errors as percentages.

### 9.2 Temporal Accuracy

Temporal relative L2 error measures prediction accuracy at each time step using the held-out spatial locations.

### 9.3 Spatial Generalization

Spatial generalization error measures prediction accuracy at the 10 held-out spatial locations across all time steps.

These locations are excluded from labeled training observations.

### 9.4 Physical Consistency

The PDE residual L2 norm measures how closely the predicted temperature field satisfies the governing heat equation.

For consistent comparisons, PDE residuals should be evaluated using the same coordinates and residual definition for all models.

The PDE residual L2 norm and root mean square (RMS) residual are different quantities.

For a grid containing N evaluation points:

PDE residual RMS = PDE residual L2 norm / sqrt(N)

For the 10,000-point reference grid, the L2 norm is 100 times the RMS residual.

For the diffusivity misspecification experiments, physical consistency is evaluated against the true governing equation using thermal diffusivity 0.1.

### 9.5 Computational Efficiency

Training and inference times are recorded in the experimental metrics.

The original NN and PINN experiments used CPU and CUDA, respectively. Extended experiments also use Apple MPS and CUDA.

Refer to the device field in each training metrics file for the actual hardware used.

The individual evaluation CSV also reports inference times over different numbers of points:

- NN: 1,000 random-test points.
- PINN: 10,000 full-grid points.

Therefore, reported runtimes should be interpreted as descriptive measurements rather than controlled computational performance comparisons.

## 10. Running the Evaluation

The evaluation pipeline supports individual comparisons, standard batch comparisons, extended three-model comparisons, and sensitivity analysis.

All commands should be executed from the repository root using the final training scripts, model checkpoints, predictions, and metrics.

The saved training artifacts can be used to regenerate the evaluation results without retraining all models.

### 10.1 Individual Experiment Evaluation

The `evaluation/evaluate.py` script evaluates a matched NN and PINN experiment.

For example, the clean fixed-sensor experiment with 100 labeled observations can be evaluated using:

```bash
python evaluation/evaluate.py --nn results/nn_sensor_n100_predictions.npz --pinn results/pinn_sensor_n100_predictions.npz --nn-model results/nn_sensor_n100_model.pt --out-dir results/evaluation/sensor_n100 --figures-dir figures/sensor_n100
```

The evaluation script:

- Loads the shared analytical reference dataset.
- Supports the different NN and PINN prediction file formats.
- Validates the shared test indices or coordinates.
- Checks matching experimental conditions.
- Calculates random-test relative L2 error.
- Calculates spatial-test relative L2 error.
- Calculates temporal relative L2 error.
- Reconstructs full-grid NN predictions when the NN checkpoint is provided.
- Calculates the NN full-grid PDE residual L2 norm.
- Loads the saved PINN full-grid PDE residual when available.
- Generates comparison figures and a CSV summary.

Both NN and PINN prediction files should be supplied. Although the `--pinn` argument is declared optional, the current implementation attempts to load it unconditionally.

The `--nn-model` argument is required for reconstructing the NN temperature field, calculating its PDE residual, and generating comparison plots.

Expected outputs include:

```text
results/evaluation/sensor_n100/
└── comparison.csv

figures/sensor_n100/
├── temperature_heatmaps.png
├── temporal_accuracy.png
└── spatial_generalization.png
```

Temperature heatmaps require full-grid PINN predictions to be available.

Use separate output and figure directories for different experimental configurations to prevent overwriting.

### 10.2 Batch Evaluation of Clean Experiments

The `evaluation/batch_evaluate.py` script automatically discovers saved NN and PINN metrics and identifies matching experimental configurations.

Run the following command to evaluate clean experiments:

```bash
python evaluation/batch_evaluate.py --results-dir results --out-dir results/evaluation_batch --figures-dir figures/evaluation_batch
```

By default, the script excludes the following from standard matched comparisons:

- Noisy experiments.
- NN + IC/BC ablation experiments.
- Physics-only PINN experiments.
- Short or smoke-test training runs.
- PINN parameter sensitivity experiments.

Excluded runs remain visible in the run inventory.

The physics-only PINN is retained separately as a zero-label reference baseline.

### 10.3 Batch Evaluation Including Noise

To include noisy experiments in the matched comparisons, run:

```bash
python evaluation/batch_evaluate.py --results-dir results --include-noise --out-dir results/evaluation_batch_noise --figures-dir figures/evaluation_batch_noise
```

This command includes both clean and noisy standard NN and supervised PINN experiments.

The ablation and sensitivity experiments remain excluded from the standard matched comparisons.

The 10% noise PINN belongs to the data-loss weight sensitivity study and is handled separately by the extended evaluation script.

### 10.4 Experiment Matching Criteria

The batch evaluation script matches NN and PINN runs using:

- Sampling pattern.
- Number of labeled observations.
- Noise level.
- Thermal diffusivity.
- Model random seed.
- Dataset filename.
- Number of neurons per hidden layer.
- Number of hidden layers.

The script also checks exclusion conditions before constructing matched pairs.

If multiple runs have the same matching configuration, they may be identified as ambiguous duplicates.

Matching metadata does not independently guarantee that prediction files and model checkpoints correspond to the latest metrics. The artifacts must also be consistent.

### 10.5 Batch Evaluation Outputs

The batch evaluation pipeline generates the following outputs.

| File | Description |
| --- | --- |
| `run_inventory.csv` | Records discovered experiments, configurations, metrics, artifact paths, and exclusion reasons |
| `matched_pairs.csv` | Records compatible standard NN and PINN experiment pairs |
| `unmatched_runs.csv` | Records eligible experiments with missing or ambiguous matches |
| `core_comparison_with_physics_only.csv` | Records matched models and the zero-label physics-only reference |
| `physics_only_baseline.csv` | Records the physics-only baseline |
| `supplementary_sensitivity_experiments.csv` | Optional sensitivity summary |

The expected output directories are:

```text
results/
├── evaluation_batch/
└── evaluation_batch_noise/
```

The reviewed main-branch repository contains 52 training metrics files.

Both batch evaluation commands were executed successfully on a separate copy of the repository using the existing saved training artifacts.

The regenerated evaluation counts were:

| Evaluation Component | Clean Only | Including Noise |
| --- | ---: | ---: |
| Discovered runs | 52 | 52 |
| Excluded runs | 40 | 37 |
| Eligible runs | 12 | 15 |
| Matched NN-PINN pairs | 6 | 7 |
| Unmatched eligible runs | 0 | 1 |
| Data-efficiency figures | 2 | 2 |

The unmatched eligible run is:

```text
nn_sensor_n100_noise10pct
```

Its corresponding PINN experiment is:

```text
pinn_sensor_n100_noise10pct_lamdata1
```

This PINN is excluded from the standard matching process because it belongs to the sensitivity experiment group.

The extended evaluation script explicitly includes this PINN in the three-model noise robustness comparison.

The committed clean batch inventory in the reviewed repository contains 44 experiment records, whereas the latest training artifact inventory contains 52 metrics files.

Regenerating the batch evaluation outputs refreshes the inventory to reflect the complete set of saved artifacts.

The noise-inclusive evaluation directory is generated by the command in Section 10.3.

To include the supplementary sensitivity inventory, run:

```bash
python evaluation/batch_evaluate.py --results-dir results --include-noise --include-sensitivity --out-dir results/evaluation_batch_noise --figures-dir figures/evaluation_batch_noise
```

This option exports the sensitivity experiments separately without including them in the standard matched-pair process.

### 10.6 PDE Residual Evaluation

The batch evaluation script reads available PINN PDE residual measurements from the saved metrics files.

The standard batch script leaves the NN PDE residual field empty.

To calculate the NN PDE residual L2 norm, use the individual evaluation script with the corresponding NN model checkpoint.

The extended evaluation script also computes PDE residual measurements for the NN and NN + IC/BC models using their saved checkpoints.

### 10.7 Ablation Experiment Evaluation

The NN + IC/BC and physics-only PINN experiments are excluded from the standard NN-PINN batch-matching process.

The NN + IC/BC variants are included in the extended three-model comparison.

These variants can also be compared with the corresponding supervised PINN using the individual evaluation script and matching prediction and checkpoint files.

The physics-only PINN should not be passed into the standard matched supervised comparison because it does not use labeled observations in its training objective.

Instead, it is analyzed as a separate reference baseline.

### 10.8 Extended Evaluation and Sensitivity Summaries

The extended evaluation pipeline supports:

- Three-model data-efficiency comparisons.
- Physical consistency comparisons.
- Noise robustness comparisons.
- Thermal diffusivity misspecification analysis.
- Data-loss weight sensitivity analysis.
- Combined misspecification and data-loss weight analysis.

Run the following commands from the repository root after the standard batch evaluation:

```bash
python evaluation/extended_evaluate.py
python summarize_misspec.py
python summarize_lamdata_noise.py
```

The extended evaluation script expects the `results/evaluation_batch/` directory to exist.

#### Three-Model Comparison

The extended evaluation generates:

```text
results/evaluation_batch/three_model_comparison.csv
```

This CSV contains 25 comparison rows excluding the header:

- Eight standard NN entries.
- Eight NN + IC/BC entries.
- Eight supervised PINN entries.
- One physics-only PINN baseline.

The extended evaluation computes NN and NN + IC/BC PDE residual norms from saved model checkpoints using the true diffusivity.

#### Extended Visualization Outputs

The extended evaluation generates figures including:

```text
figures/
├── data_efficiency_three_models.png
├── physical_consistency_three_models.png
├── noise_robustness_three_models.png
└── temporal_accuracy_misspecified_alpha.png
```

#### Thermal Diffusivity Sensitivity

```bash
python summarize_misspec.py
```

This script summarizes the thermal diffusivity misspecification experiments using the corresponding saved metrics files.

The generated visualization is:

```text
figures/misspecified_alpha.png
```

#### Data-Loss Weight and Noise Sensitivity

```bash
python summarize_lamdata_noise.py
```

This script summarizes the relationship between observation noise, data-loss weight, and model performance.

The generated visualization is:

```text
figures/lamdata_noise.png
```

### 10.9 Evaluation Verification Status

The following evaluation procedures completed successfully on a separate copy of the reviewed integrated repository using the existing saved training artifacts:

- Individual clean fixed-sensor NN-PINN evaluation.
- Standard clean batch evaluation.
- Noise-inclusive batch evaluation.
- Extended three-model evaluation.
- Thermal diffusivity sensitivity summary.
- Data-loss weight and noise sensitivity summary.

The evaluation execution checks confirm that the saved training artifacts can be processed by the evaluation pipeline.

These checks do not establish full training reproducibility or exact numerical identity across hardware platforms.

The regenerated outputs have not been pushed back to the GitHub repository. The committed batch inventory should be refreshed to reflect the complete artifact set.

## 11. Visualization

The primary visualization utilities are implemented in `evaluation/plots.py`.

The extended evaluation and sensitivity summary scripts generate additional figures.

| Visualization | Description |
| --- | --- |
| Temperature heatmaps | Compares analytical, NN, and PINN temperature distributions |
| Absolute error heatmaps | Displays prediction errors across space and time |
| Data-efficiency curves | Compares prediction accuracy across labeled-data budgets |
| Temporal accuracy plots | Compares prediction errors over time |
| Spatial generalization plots | Compares errors at held-out spatial locations |
| Three-model comparisons | Compares NN, NN + IC/BC, and PINN performance |
| Physical consistency plots | Compares PDE residual measurements |
| Noise robustness plots | Evaluates prediction accuracy under noisy observations |
| Diffusivity sensitivity plots | Evaluates the effect of misspecified PDE diffusivity |
| Data-loss weight sensitivity plots | Evaluates the balance between data and physics losses |

### 11.1 Temperature and Error Heatmaps

The individual evaluation script generates temperature and absolute error heatmaps when the NN checkpoint and PINN full-grid predictions are available.

The temperature plots use a shared temperature color scale.

The absolute error plots use a shared error color scale to support consistent visual comparisons.

### 11.2 Temporal Accuracy

Temporal accuracy plots use a logarithmic error axis to display differences between NN and PINN prediction errors across time.

### 11.3 Spatial Generalization

Spatial generalization plots use a logarithmic error axis to compare relative L2 errors at held-out spatial locations.

The logarithmic scale is useful because PINN prediction errors can be substantially smaller than NN prediction errors.

### 11.4 Data Efficiency

The standard batch evaluation script automatically generates data-efficiency curves when at least two distinct matched observation budgets are available for the same experimental group.

The standard data-efficiency plots use random-test relative L2 errors and a linear error axis.

The completed experiments generate:

- A clean random-sampling data-efficiency curve using 50, 100, 500, and 1,000 labeled observations.
- A clean fixed-sensor data-efficiency curve using 50 and 100 labeled observations.

The noisy experiments contain only one observation budget and therefore do not automatically produce a separate standard data-efficiency curve.

The extended evaluation instead generates a three-model noise robustness plot.

Spatial-test data-efficiency curves can be generated separately using the saved spatial-test errors.

### 11.5 Extended Visualizations

The extended evaluation and sensitivity summary scripts generate visual comparisons for:

- NN, NN + IC/BC, and PINN across labeled-data budgets.
- PDE residual norms across the three supervised model variants.
- Performance under 0%, 5%, and 10% observation noise.
- Sensitivity to incorrect PDE diffusivity.
- Sensitivity to different data-loss weights.

These visualizations complement the standard matched-pair evaluation figures.

### 11.6 Figure Outputs

Figure resolution depends on the plotting script.

Separate figure directories should be used for individual experiments, clean batch evaluation, and batch evaluation including noise.

This prevents figures from different experimental configurations from being overwritten.

## 12. Reproducibility Considerations

The following practices support consistent and reproducible experiments:

- Use the same analytical reference dataset for all model variants.
- Use identical labeled observation indices for matched supervised experiments.
- Use identical noise values and noise levels.
- Preserve the validation and test splits.
- Preserve the true reference diffusivity.
- Vary the PDE diffusivity only in deliberate misspecification experiments.
- Use matching network architectures.
- Use matching initialization strategies.
- Use matching optimizer schedules.
- Record model architecture and training hyperparameters.
- Record all loss weights.
- Record dataset and model random seeds.
- Preserve the final source code revision.
- Save trained model checkpoints and prediction files.
- Save evaluation metrics and generated figures.
- Record software versions and hardware configurations.
- Keep smoke-test artifacts separate from final experimental artifacts.
- Avoid mixing earlier experimental outputs with the latest reruns.
- Distinguish sensitivity configurations from the primary matched comparisons.

The default dataset and model random seeds are set to zero.

The NN and PINN implementations share the following default training configuration:

- Four hidden layers with 50 neurons per layer.
- Tanh activation.
- Xavier normal weight initialization and zero biases.
- Adam optimization with an initial learning rate of 0.001.
- StepLR learning-rate scheduling.
- 20,000 Adam training steps.
- L-BFGS fine-tuning with a maximum of 500 iterations.

Fixed random seeds improve reproducibility but do not guarantee identical numerical results across different hardware platforms and software versions.

Sensitivity experiments that repeat baseline parameter configurations under different names should not be interpreted as independent random-seed trials.

## 13. Known Limitations

The current experimental setup has the following limitations:

1. The benchmark uses a simplified one-dimensional heat equation with constant thermal diffusivity.

2. The reference data is generated analytically rather than collected from real-world temperature sensors.

3. The default fixed-sensor dataset supports a limited number of labeled observations. Larger sensor observation budgets require changes to the dataset generation configuration.

4. Although the NN and PINN share the same architecture, initialization strategy, and optimizer schedule, their training objectives and physics-based sampling procedures differ.

5. The baseline experiments assume that the governing equation, thermal diffusivity, initial conditions, and boundary conditions are known. The diffusivity misspecification experiments investigate incorrect physical parameters, but other forms of physics uncertainty remain outside the benchmark.

6. PINN training introduces additional computational cost because automatic differentiation is required to calculate PDE residuals.

7. The experiments were executed using different hardware platforms, including CPU, CUDA, and Apple MPS. Their training times should not be interpreted as controlled computational efficiency comparisons.

8. Some reported inference times cover different numbers of evaluation points and are therefore not directly comparable.

9. Experiments using a single random seed do not establish performance variability across multiple independent training runs.

10. Exact dependency versions are not currently pinned.

11. The standard batch evaluation script does not calculate NN PDE residual measurements. These measurements require individual or extended evaluation using the corresponding model checkpoints.

12. The evaluation pipeline has been checked using saved experimental artifacts. Complete retraining in a fresh environment and cross-device numerical reproducibility have not been verified.

13. The committed batch evaluation inventory in the reviewed repository is older than the complete saved training artifact set and should be regenerated.

Potential future work includes:

- Evaluating more complex heat transfer problems.
- Extending the diffusivity misspecification study to unknown or spatially varying coefficients.
- Studying uncertain initial and boundary conditions.
- Exploring adaptive loss weighting and collocation sampling.
- Performing experiments using multiple independent random seeds.
- Conducting controlled runtime comparisons using identical hardware.
- Evaluating higher-dimensional and real-world physical systems.

## 14. Final Results and Verification

The final integrated repository contains 52 saved training metrics files, covering the original benchmark, extended NN + IC/BC experiments, noise robustness experiments, thermal diffusivity sensitivity studies, data-loss weight sensitivity studies, and the physics-only baseline.

The extended three-model comparison contains 24 supervised model entries and one physics-only reference.

The saved training artifacts provide the basis for reproducing the reported evaluation results and visualizations.

### 14.1 Reproducing Evaluation Results from Saved Artifacts

This is the recommended approach for reproducing the reported experimental comparisons without repeating the full training process.

1. Clone the repository using the instructions in Section 3.
2. Create and activate a virtual environment.
3. Install the required dependencies.
4. Use the committed analytical dataset and saved training artifacts.
5. Execute the individual evaluation command in Section 10.1.
6. Execute the clean batch evaluation command in Section 10.2.
7. Execute the noise-inclusive batch evaluation command in Section 10.3.
8. Execute the extended evaluation and sensitivity summary commands in Section 10.8.
9. Review the generated CSV files, evaluation metrics, and figures.
10. Compare the regenerated outputs with the results reported in the final project presentation.

The expected standard evaluation counts and extended comparison size are documented in Section 10.

### 14.2 Reproducing Training from Scratch

Full training reproduction should be performed using a separate working copy of the repository to avoid overwriting the committed experimental artifacts.

1. Set up the Python environment as described in Section 3.
2. Generate the analytical dataset using Section 4.
3. Run the NN sanity check described in Section 6.2.
4. Run the PINN quick training check described in Section 7.2.
5. Execute the standard NN training commands described in Section 6.
6. Execute the NN + IC/BC ablation training commands described in Section 6.6.
7. Execute the supervised and physics-only PINN training commands described in Sections 7.3–7.6.
8. Execute the extended PINN sensitivity experiments described in Section 7.8.
9. Ensure smoke-test artifacts are stored separately from the full experimental results.
10. Regenerate the individual, batch, and extended evaluation outputs described in Section 10.
11. Compare the regenerated experimental results and figures with the saved reference outputs.

Full training reproduction requires substantially more computational resources than evaluation from saved artifacts.

### 14.3 Verification Checklist

The following verification status applies to the reviewed main-branch repository snapshot.

- [x] All 52 saved training metrics files inspected.
- [x] Individual clean fixed-sensor NN-PINN evaluation completed.
- [x] Clean batch evaluation completed.
- [x] Six clean standard NN-PINN pairs identified.
- [x] Noise-inclusive batch evaluation completed.
- [x] Seven standard NN-PINN pairs identified when noise is included.
- [x] One unmatched eligible 10% noise NN identified and explained.
- [x] Extended three-model evaluation completed.
- [x] Twenty-five extended comparison rows identified.
- [x] Thermal diffusivity sensitivity summary executed.
- [x] Data-loss weight and noise sensitivity summary executed.
- [x] Evaluation figures generated from saved artifacts.
- [ ] Refresh the committed batch evaluation inventory using the complete training artifact set.
- [ ] Confirm final presentation values against the regenerated evaluation outputs.
- [ ] Verify dataset regeneration and training sanity checks in a fresh environment.
- [ ] Verify complete model retraining.
- [ ] Record the original Python and dependency versions, where available.
- [ ] Confirm that the research background and reproducibility documentation are included in the final main branch.
- [ ] Confirm that the README links to the project documentation.

The verification above applies to the reviewed repository snapshot and does not automatically certify subsequent revisions.

Fixed random seeds, shared reference data, consistent evaluation splits, and documented training configurations support reproducibility.

However, exact numerical identity is not guaranteed across different hardware platforms and dependency versions.

The evaluation pipeline has been verified using saved training artifacts, while complete model retraining remains unverified.
