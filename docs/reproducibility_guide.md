# Reproducibility Guide

## 1. Overview

This guide describes how to reproduce the experiments conducted for the
CISC889 project, "NN vs. PINN for the 1D Heat Equation."

The project compares a standard Neural Network (NN) and a
Physics-Informed Neural Network (PINN) under different amounts and
spatial distributions of labeled temperature observations.

Both models use a shared analytical reference dataset and common
evaluation splits to support a consistent comparison.

For additional research background, motivation, and literature review,
see [Research Background](research_background.md).

## 2. Repository Structure

The intended repository structure after integrating all team
contributions is:

```text
sciml-pinn-benchmark/
│
├── data/
│   └── heat1d_alpha0.1_seed0.npz
├── docs/
│   ├── research_background.md
│   └── reproducibility_guide.md
├── evaluation/
│   ├── evaluate.py
│   ├── metrics.py
│   └── plots.py
├── figures/
├── results/
├── generate_data.py
├── train_nn.py
├── train_pinn.py
├── requirements.txt
└── README.md
```

| File or Directory | Description |
| --- | --- |
| `data/` | Shared reference dataset and evaluation splits |
| `docs/` | Research background and reproducibility documentation |
| `evaluation/` | Evaluation metrics and visualization utilities |
| `figures/` | Generated reference and experimental figures |
| `results/` | Model checkpoints, predictions, metrics, and training history |
| `generate_data.py` | Generates and verifies the analytical dataset |
| `train_nn.py` | Trains the standard neural network |
| `train_pinn.py` | Trains the physics-informed neural network |
| `requirements.txt` | Required Python libraries |
| `README.md` | Main project overview and execution instructions |

## 3. Environment Setup

### 3.1 Software Requirements

The project is implemented in Python using the following libraries:

- NumPy: Numerical operations and dataset generation.
- PyTorch: Neural network implementation, training, and automatic
  differentiation.
- Matplotlib: Visualization of temperatures, prediction errors, and
  model performance.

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

The current requirements file does not specify exact library versions.
For improved reproducibility, record the Python and dependency versions
used for the final experiments.

```bash
python --version
pip freeze
```

## 4. Dataset Generation

The dataset is generated using the analytical solution of the
one-dimensional heat equation.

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

The dataset contains the spatial and temporal coordinates, analytical
temperature values, thermal diffusivity, random seed, training indices,
validation indices, test indices, and noise information.

The script also verifies the initial condition, boundary conditions,
temperature decay, and dataset partitioning.

### 4.3 Dataset Splits

| Dataset Component | Number of Samples |
| --- | --- |
| Total reference samples | 10,000 |
| Training pool | 7,000 |
| Validation set | 1,000 |
| Random test set | 1,000 |
| Spatial test set | 1,000 |

The spatial test set contains all temporal observations at 10 held-out
interior spatial locations.

These locations are excluded from labeled training data, allowing the
models to be evaluated on spatial generalization.

## 5. Training Data Configurations

### 5.1 Random Sampling

Labeled observations are selected from the shared training pool.

The proposed observation budgets are:

- 50 observations
- 100 observations
- 500 observations
- 1,000 observations

The training pool is shuffled using a fixed seed. Smaller observation
sets are nested within larger observation sets.

### 5.2 Fixed-Sensor Sampling

Temperature observations are collected at five fixed spatial locations
over multiple time steps.

The default generated dataset supports:

| Labeled Observations | Observations per Sensor |
| --- | --- |
| 50 | 10 |
| 100 | 20 |

Larger fixed-sensor budgets require changes to the dataset generation
configuration and must respect the available training points at each
sensor.

### 5.3 Noisy Observations

The dataset stores fixed Gaussian noise values that can be applied to
the labeled training observations.

A noise level of 0.05 represents Gaussian noise scaled by 5% of the
standard deviation of the reference temperature field.

Both models use the same training indices and noise values when
configured with matching parameters.

Validation and test evaluation use the clean analytical solution.

## 6. Standard Neural Network Training

The standard NN uses a multilayer perceptron to predict temperature
from spatial and temporal coordinates.

The model is trained by minimizing mean squared error between predicted
temperatures and labeled training observations.

### 6.1 Default Training Configuration

| Parameter | Value |
| --- | --- |
| Input features | Spatial coordinate x and time t |
| Output | Predicted temperature |
| Hidden layers | 4 |
| Neurons per hidden layer | 50 |
| Activation function | Tanh |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Training steps | 20,000 |
| Loss function | Mean squared error |
| Model random seed | 0 |
| Default training device | CPU |

### 6.2 Sanity Check

Before training, verify that the model can memorize a small set of
eight observations.

```bash
python train_nn.py --sanity-check
```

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

### 6.5 Noisy Observation Experiment

```bash
python train_nn.py --pattern sensor --n-train 100 --noise 0.05
```

### 6.6 Training Outputs

The NN training script saves model checkpoints, prediction arrays,
and evaluation metrics in the `results/` directory.

For example, the random experiment with 100 observations produces:

```text
results/
├── nn_random_n100_model.pt
├── nn_random_n100_predictions.npz
└── nn_random_n100_metrics.json
```

The metrics file records training configuration, prediction errors,
training time, inference time, and validation performance.

## 7. Physics-Informed Neural Network Training

The PINN uses a multilayer perceptron with additional physics-based
constraints derived from the heat equation.

The total training loss includes:

- Data loss
- PDE residual loss
- Boundary condition loss
- Initial condition loss

Automatic differentiation is used to calculate the derivatives
required by the governing equation.

### 7.1 Default Training Configuration

| Parameter | Value |
| --- | --- |
| Input features | Spatial coordinate x and time t |
| Output | Predicted temperature |
| Hidden layers | 4 |
| Neurons per hidden layer | 50 |
| Activation function | Tanh |
| Initialization | Xavier normal |
| Primary optimizer | Adam |
| Initial learning rate | 0.001 |
| Adam training steps | 20,000 |
| Fine-tuning optimizer | L-BFGS |
| Maximum L-BFGS iterations | 500 |
| Interior collocation points | 10,000 |
| Boundary points | 200 per boundary |
| Initial condition points | 200 |
| Collocation resampling interval | 500 steps |
| Data loss weight | 1.0 |
| PDE loss weight | 1.0 |
| Boundary loss weight | 1.0 |
| Initial condition loss weight | 1.0 |
| Model random seed | 0 |

The PINN uses a learning-rate scheduler during Adam training.
The training device is selected automatically based on hardware
availability, including CUDA, MPS, or CPU.

### 7.2 Quick Training Check

A shorter training configuration is available to check whether the
PINN training pipeline runs successfully.

```bash
python train_pinn.py --quick --name pinn_smoke_test
```

This configuration uses 2,000 Adam steps and a maximum of 100 L-BFGS
iterations.

It is intended for testing the pipeline rather than reporting final
experimental results.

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

### 7.6 Physics-Only Experiment

The PINN also supports training without using labeled observations
in the training loss.

```bash
python train_pinn.py --no-data
```

This experiment investigates the contribution of physical constraints
without supervised temperature measurements.

### 7.7 Training Outputs

For the random experiment with 100 labeled observations, the PINN
training script produces:

```text
results/
├── pinn_random_n100_model.pt
├── pinn_random_n100_predictions.npz
├── pinn_random_n100_metrics.json
└── pinn_random_n100_history.json
```

The output files contain the trained model, predictions, evaluation
metrics, and training loss history.

## 8. Experimental Comparison

The following configurations are supported by the current scripts
and default dataset.

| Experiment | Sampling Pattern | Labels | Noise |
| --- | --- | --- | --- |
| Random-50 | Random | 50 | 0% |
| Random-100 | Random | 100 | 0% |
| Random-500 | Random | 500 | 0% |
| Random-1000 | Random | 1,000 | 0% |
| Sensor-50 | Fixed sensors | 50 | 0% |
| Sensor-100 | Fixed sensors | 100 | 0% |
| Sensor-100-Noisy | Fixed sensors | 100 | 5% |

These configurations describe supported experiments, not confirmation
that every experiment has been completed.

The final set of completed experiments should be confirmed using
the saved metrics and prediction files.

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

Relative L2 error is used as the primary prediction accuracy metric.
Lower values indicate predictions that are closer to the analytical
reference solution.

The PDE residual norm provides an additional measure of how closely
the predicted solution satisfies the heat equation.

For a fair comparison, PDE residuals should be evaluated using the
same coordinates and residual definition for both models.

## 10. Running the Evaluation

The intended evaluation workflow loads the shared reference dataset
and prediction files generated by both models.

For example:

```bash
python evaluation/evaluate.py --nn results/nn_random_n100_predictions.npz --pinn results/pinn_random_n100_predictions.npz --out-dir results/evaluation/random_n100
```

Using a separate output directory for each experiment prevents
comparison figures and tables from being overwritten.

Expected evaluation outputs include:

```text
results/evaluation/random_n100/
├── temporal_accuracy.png
├── spatial_generalization.png
└── comparison.csv
```

The evaluation script checks that prediction indices and reference
temperatures match the shared dataset.

**Integration status:** The prediction file formats produced by the
PINN and expected by the evaluation script currently require alignment.
The evaluation command must be verified after the team integrates
the final scripts.

## 11. Visualization

The visualization utilities are implemented in `evaluation/plots.py`.

| Visualization | Description |
| --- | --- |
| Temperature heatmaps | Compares analytical, NN, and PINN temperature distributions |
| Absolute error heatmaps | Displays prediction errors across space and time |
| Data efficiency curves | Compares accuracy across labeled-data budgets |
| Temporal accuracy plots | Compares prediction errors over time |
| Spatial generalization plots | Compares errors at held-out spatial locations |

The current evaluation script automatically generates temporal
accuracy and spatial generalization plots when both compatible
prediction files are provided.

Temperature heatmaps require full-grid predictions from both models.

Data efficiency curves require results from multiple observation
budgets.

PDE residual comparisons require access to the trained differentiable
models and common evaluation coordinates.

## 12. Reproducibility Considerations

The following practices support consistent and reproducible experiments:

- Use the same reference dataset for both models.
- Use identical labeled observation indices.
- Use identical noise values and noise levels.
- Preserve the validation and test splits.
- Use consistent thermal diffusivity values.
- Record model architecture and training hyperparameters.
- Record dataset and model random seeds.
- Save trained model checkpoints and prediction files.
- Save evaluation metrics and generated figures.
- Record software versions and hardware configurations.

The default dataset and model random seeds are set to zero.

Fixed random seeds improve reproducibility but do not guarantee
identical numerical results across different hardware platforms
and software versions.

## 13. Known Limitations

The current experimental setup has the following limitations:

1. The benchmark uses a simplified one-dimensional heat equation
   with constant thermal diffusivity.

2. The reference data is generated analytically rather than collected
   from real-world temperature sensors.

3. The default fixed-sensor dataset supports a limited number of
   labeled observations.

4. Although the NN and PINN use comparable network architectures,
   their initialization, optimization schedules, and model selection
   procedures differ. These differences should be considered when
   interpreting performance comparisons.

5. PINN training introduces additional computational cost because
   automatic differentiation is required to calculate PDE residuals.

6. Training and inference times may not be directly comparable if
   the models are executed on different hardware.

7. Experiments using a single random seed do not establish performance
   variability across multiple independent training runs.

8. Exact dependency versions are not currently pinned.

9. The evaluation pipeline requires final integration and verification
   of compatible prediction formats, model interfaces, and metric keys.

## 14. Final Results and Verification

Before final submission, confirm that:

- The final repository contains all required source files.
- The dataset can be regenerated successfully.
- Both models can be trained using the documented commands.
- Prediction files are compatible with the evaluation script.
- The evaluation commands generate the expected outputs.
- Completed experiment configurations and metrics are preserved.
- Final figures and reported results match the saved experimental data.
- Software versions and hardware details are recorded.

The final quantitative findings should be documented using the
verified experimental outputs and presented in the final project
presentation.
