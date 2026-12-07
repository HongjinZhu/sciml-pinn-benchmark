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

A total of 17 training experiments have been completed, including nine NN-based experiments and eight PINN experiments. All experiments use a  shared analytical reference dataset and consistent evaluation splits.

For additional research background, motivation, and literature review, see [Research Background](research_background.md).

## 2. Repository Structure

The repository is organized as follows:

```text
sciml-pinn-benchmark/
│
├── data/
│   └── heat1d_alpha0.1_seed0.npz
├── docs/
│   ├── research_background.md
│   └── reproducibility_guide.md
├── evaluation/
│   ├── batch_evaluate.py
│   ├── evaluate.py
│   ├── metrics.py
│   └── plots.py
├── figures/
├── results/
│   ├── evaluation/
│   ├── evaluation_batch/
│   
├── generate_data.py
├── train_nn.py
├── train_pinn.py
├── requirements.txt
└── README.md
```

| File or Directory | Description |
| ----------------- | ----------- |
| `data/` | Shared reference dataset and evaluation splits |
| `docs/` | Research background and reproducibility documentation |
| `evaluation/` | Individual and batch evaluation utilities |
| `figures/` | Generated reference and experimental figures |
| `results/` | Model checkpoints, predictions, metrics, training history, and evaluation outputs |
| `generate_data.py` | Generates and verifies the analytical dataset |
| `train_nn.py` | Trains the standard NN and NN + IC/BC variants |
| `train_pinn.py` | Trains the supervised and physics-only PINN variants |
| `evaluation/evaluate.py` | Evaluates individual matched experiments |
| `evaluation/batch_evaluate.py` | Discovers and compares multiple experimental runs |
| `evaluation/metrics.py` | Implements evaluation metrics |
| `evaluation/plots.py` | Implements visualization utilities |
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

The completed NN experiments were executed on CPU, while the completed PINN experiments were executed using CUDA.

## 4. Dataset Generation

The dataset is generated using the analytical solution of the one-dimensional heat equation.

No external dataset is required.

Run the following command from the repository root:

```bash
python generate_data.py
```

### 4.1 Default Dataset Configuration

| Parameter | Value |
| --------- | ----- |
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
| ----------------- | ----------------- |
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
| -------------------- | ----------------------- |
| 50 | 10 |
| 100 | 20 |

The sensor observations are selected from the shared training pool and do not overlap with held-out spatial locations.

Larger fixed-sensor budgets require changes to the dataset generation configuration and must respect the available training points at each sensor.

### 5.3 Noisy Observations

The dataset stores fixed Gaussian noise values that can be applied to the labeled training observations.

A noise level of 0.05 represents Gaussian noise scaled by 5% of the standard deviation of the reference temperature field.

For the default dataset, the standard deviation of the reference temperature field is approximately 0.2364. Therefore, the Gaussian noise standard deviation at the 5% noise level is approximately 0.0118.

The completed noisy experiments use 100 labeled observations collected from five fixed sensors.

Both models use the same training indices and noise values when configured with matching parameters.

Validation and test evaluation always use the clean analytical solution.

## 6. Standard Neural Network Training

The standard NN uses a multilayer perceptron to predict temperature from spatial and temporal coordinates.

The model is trained by minimizing mean squared error between predicted temperatures and labeled training observations.

The updated NN implementation uses the same network architecture, initialization strategy, and optimizer schedule as the PINN.

### 6.1 Default Training Configuration

| Parameter | Value |
| --------- | ----- |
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

The completed NN experiments were executed on CPU.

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

### 6.5 Noisy Observation Experiment

```bash
python train_nn.py --pattern sensor --n-train 100 --noise 0.05
```

### 6.6 NN + IC/BC Ablation Experiments

The optional `--ic-bc` flag adds initial and boundary condition penalties to the standard NN data loss without introducing the PDE residual loss.

The additional constraints use the following configuration:

| Parameter | Value |
| --------- | ----- |
| Boundary points | 200 per boundary |
| Initial condition points | 200 |
| Resampling interval | 500 steps |
| Initial condition loss weight | 1.0 |
| Boundary condition loss weight | 1.0 |
| PDE residual loss | Not included |

The types and counts of initial and boundary constraints match those used by the PINN, although the sampled coordinates need not be identical.

The clean and noisy ablation experiments can be reproduced using:

```bash
python train_nn.py --pattern sensor --n-train 100 --ic-bc
python train_nn.py --pattern sensor --n-train 100 --noise 0.05 --ic-bc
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

Noisy experiments include the `_noise5pct` suffix in their experiment names.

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
| --------- | ----- |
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

The completed PINN experiments were executed using CUDA.

### 7.2 Quick Training Check

A shorter training configuration is available to check whether the PINN training pipeline runs successfully.

```bash
python train_pinn.py --quick --name pinn_smoke_test
```

This configuration uses 2,000 Adam steps and a maximum of 100 L-BFGS iterations.

It is intended for testing the pipeline rather than reporting final experimental results.

The separate experiment name prevents the quick training outputs from overwriting the full training results.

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

## 8. Experimental Comparison

A total of 17 completed training runs are included in the experimental study.

| Sampling Pattern | Labeled Observations | Noise | Standard NN | NN + IC/BC | PINN |
| ---------------- | -------------------- | ----- | ----------- | ---------- | ---- |
| Random | 50 | 0% | Yes | - | Yes |
| Random | 100 | 0% | Yes | - | Yes |
| Random | 500 | 0% | Yes | - | Yes |
| Random | 1,000 | 0% | Yes | - | Yes |
| Fixed sensor | 50 | 0% | Yes | - | Yes |
| Fixed sensor | 100 | 0% | Yes | Yes | Yes |
| Fixed sensor | 100 | 5% | Yes | Yes | Yes |
| Physics-only | 0 | 0% | - | - | Yes |
| Total | | | 7 | 2 | 8 |

The experiments consist of:

- Seven standard NN runs.
- Two NN + IC/BC ablation runs.
- Seven supervised PINN runs.
- One physics-only PINN run.

The seven standard NN and supervised PINN pairs form the primary matched comparisons.

The two NN + IC/BC runs and the physics-only PINN run are analyzed separately as ablation experiments.

All completed runs use thermal diffusivity 0.1 and model random seed 0.

## 9. Evaluation Metrics

The evaluation utilities are located in the `evaluation/` directory.

| Metric | Purpose |
| ------ | ------- |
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

For consistent comparisons, PDE residuals should be evaluated using the same coordinates and residual definition for both models.

The PDE residual L2 norm and root mean square (RMS) residual are different quantities.

For a grid containing N evaluation points:

PDE residual RMS = PDE residual L2 norm / sqrt(N)

For the 10,000-point reference grid, the L2 norm is 100 times the RMS residual.

### 9.5 Computational Efficiency

Training and inference times are recorded in the experimental metrics.

However, the completed NN and PINN experiments were executed using different hardware:

- NN: CPU.
- PINN: CUDA.

The individual evaluation CSV also reports inference times over different numbers of points:

- NN: 1,000 random-test points.
- PINN: 10,000 full-grid points.

Therefore, the reported runtimes should be interpreted as descriptive measurements rather than controlled computational performance comparisons.

## 10. Running the Evaluation

The evaluation pipeline supports both individual and batch comparisons.

All commands should be executed from the repository root after the latest training scripts, model checkpoints, predictions, and metrics have been integrated.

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

Excluded runs remain visible in the run inventory.

### 10.3 Batch Evaluation Including Noise

To include noisy experiments in the matched comparisons, run:

```bash
python evaluation/batch_evaluate.py --results-dir results --include-noise --out-dir results/evaluation_batch_noise --figures-dir figures/evaluation_batch_noise
```

This command includes both clean and noisy standard NN and supervised PINN experiments.

The ablation experiments remain excluded from the primary matched comparisons.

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

Matching metadata does not independently guarantee that prediction files and model checkpoints correspond to the latest metrics. The artifacts must also be verified.

### 10.5 Batch Evaluation Outputs

Both batch evaluation commands generate the following files:

| File | Description |
| ---- | ----------- |
| `run_inventory.csv` | Records discovered experiments, configurations, metrics, artifact paths, and exclusion reasons |
| `matched_pairs.csv` | Records compatible standard NN and PINN experiment pairs |
| `unmatched_runs.csv` | Records eligible experiments with missing or ambiguous matches |

The expected output structure is:

```text
results/
├── evaluation_batch/
│   ├── run_inventory.csv
│   ├── matched_pairs.csv
│   └── unmatched_runs.csv
└── evaluation_batch_noise/
    ├── run_inventory.csv
    ├── matched_pairs.csv
    └── unmatched_runs.csv
```

Assuming the results directory contains exactly the 17 completed experiments with compatible metadata, the expected evaluation counts are:

| Evaluation Component | Clean Only | Including Noise |
| -------------------- | ---------- | --------------- |
| Discovered runs | 17 | 17 |
| Excluded runs | 5 | 3 |
| Eligible runs | 12 | 14 |
| Matched NN-PINN pairs | 6 | 7 |
| Unmatched eligible runs | 0 | 0 |
| Data-efficiency figures | 2 | 2 |

These counts must be verified after integrating the latest training artifacts and regenerating the evaluation outputs.

### 10.6 PDE Residual Evaluation

The batch evaluation script reads available PINN PDE residual measurements from the saved metrics files.

The batch script leaves the NN PDE residual field empty.

To calculate the NN PDE residual L2 norm, use the individual evaluation script with the corresponding NN model checkpoint.

### 10.7 Ablation Experiment Evaluation

The NN + IC/BC and physics-only PINN experiments are excluded from the standard batch-matching process.

Their results should be analyzed separately using the saved metrics files.

The NN + IC/BC variants can also be compared with the corresponding supervised PINN using the individual evaluation script and matching prediction and checkpoint files.

The physics-only PINN should not be passed into the standard matched supervised comparison because it does not use labeled observations in its training objective.

### 10.8 Evaluation Integration Status

The updated evaluation implementation supports both NN and PINN prediction formats.

Previously generated evaluation CSV files contain earlier NN results and must be regenerated using the latest NN checkpoints, predictions, and metrics.

The evaluation commands and expected outputs described in this guide are based on the supplied implementation. End-to-end execution must be verified after final repository integration.

## 11. Visualization

The visualization utilities are implemented in `evaluation/plots.py`.

| Visualization | Description |
| ------------- | ----------- |
| Temperature heatmaps | Compares analytical, NN, and PINN temperature distributions |
| Absolute error heatmaps | Displays prediction errors across space and time |
| Data-efficiency curves | Compares prediction accuracy across labeled-data budgets |
| Temporal accuracy plots | Compares prediction errors over time |
| Spatial generalization plots | Compares errors at held-out spatial locations |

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

The batch evaluation script automatically generates data-efficiency curves when at least two distinct matched observation budgets are available for the same experimental group.

The implemented data-efficiency plots use random-test relative L2 errors and a linear error axis.

The completed experiments are expected to produce:

- A clean random-sampling data-efficiency curve using 50, 100, 500, and 1,000 labeled observations.
- A clean fixed-sensor data-efficiency curve using 50 and 100 labeled observations.

The noisy experiments contain only one observation budget and therefore do not automatically produce a separate data-efficiency curve.

Spatial-test data-efficiency curves require separate plotting using the saved spatial-test errors.

### 11.5 Figure Outputs

Figures are saved at 300 DPI.

Separate figure directories should be used for individual experiments, clean batch evaluation, and batch evaluation including noise.

This prevents figures from different experimental configurations from being overwritten.

## 12. Reproducibility Considerations

The following practices support consistent and reproducible experiments:

- Use the same reference dataset for all model variants.
- Use identical labeled observation indices for matched supervised experiments.
- Use identical noise values and noise levels.
- Preserve the validation and test splits.
- Use consistent thermal diffusivity values.
- Use matching network architectures.
- Use matching initialization strategies.
- Use matching optimizer schedules.
- Record model architecture and training hyperparameters.
- Record dataset and model random seeds.
- Preserve the latest source code revision.
- Save trained model checkpoints and prediction files.
- Save evaluation metrics and generated figures.
- Record software versions and hardware configurations.
- Avoid mixing earlier experimental outputs with the latest reruns.

The default dataset and model random seeds are set to zero.

The updated NN and PINN implementations share the following training configuration:

- Four hidden layers with 50 neurons per layer.
- Tanh activation.
- Xavier normal weight initialization and zero biases.
- Adam optimization with an initial learning rate of 0.001.
- StepLR learning-rate scheduling.
- 20,000 Adam training steps.
- L-BFGS fine-tuning with a maximum of 500 iterations.

Fixed random seeds improve reproducibility but do not guarantee identical numerical results across different hardware platforms and software versions.

## 13. Known Limitations

The current experimental setup has the following limitations:

1. The benchmark uses a simplified one-dimensional heat equation with constant thermal diffusivity.

2. The reference data is generated analytically rather than collected from real-world temperature sensors.

3. The default fixed-sensor dataset supports a limited number of labeled observations. Larger sensor observation budgets require changes to the dataset generation configuration.

4. Although the NN and PINN now share the same architecture, initialization strategy, and optimizer schedule, their training objectives and physics-based sampling procedures differ.

5. The governing equation, thermal diffusivity, initial conditions, and boundary conditions are fully known. This provides favorable conditions for physics-informed learning and may not represent more challenging real-world applications.

6. PINN training introduces additional computational cost because automatic differentiation is required to calculate PDE residuals.

7. The completed NN and PINN experiments were executed using different hardware. Their training times should not be interpreted as controlled computational efficiency comparisons.

8. Reported inference times cover different numbers of evaluation points and are therefore not directly comparable.

9. Experiments using a single random seed do not establish performance variability across multiple independent training runs.

10. Exact dependency versions are not currently pinned.

11. The batch evaluation script does not calculate NN PDE residual measurements. These measurements require individual evaluation using the corresponding NN checkpoint.

12. The updated evaluation pipeline and regenerated outputs require final end-to-end verification after repository integration.

Potential future work includes:

- Evaluating more complex heat transfer problems.
- Investigating unknown or incorrect thermal diffusivity values.
- Studying uncertain initial and boundary conditions.
- Exploring adaptive loss weighting and collocation sampling.
- Performing experiments using multiple random seeds.
- Conducting controlled runtime comparisons using identical hardware.

## 14. Final Results and Verification

The experimental study includes 17 completed training runs.

The saved training metrics provide evidence of the completed experimental configurations and model performance.

Before final submission, confirm that:

- The final repository contains all required source files.
- The dataset can be regenerated successfully.
- The NN sanity check completes successfully.
- The PINN quick training check completes successfully.
- The documented training commands match the final implementation.
- All 17 completed experimental configurations and metrics are preserved.
- The latest model checkpoints and prediction files are available.
- Prediction files are compatible with the evaluation scripts.
- The individual evaluation commands generate the expected outputs.
- The batch evaluation commands generate the expected inventory and matched-pair files.
- Six clean standard NN-PINN pairs are identified.
- Seven standard NN-PINN pairs are identified when noisy experiments are included.
- The three ablation experiments are retained in the inventory and analyzed separately.
- Earlier evaluation CSV files and figures are regenerated using the latest experimental artifacts.
- Final figures and reported results match the saved experimental data.
- Software versions and hardware details are recorded.
- The main README links to the reproducibility guide and research background documentation.

The final quantitative findings should be documented using the verified experimental outputs and presented in the final project presentation.

This guide documents the supplied implementation and completed training experiments. It does not certify that the integrated repository has been executed successfully. Final execution and evaluation verification remain necessary before submission.
