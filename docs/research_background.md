# Research Background and Motivation

## 1. Research Problem

Heat transfer is an important physical process that describes how temperature changes across different locations over time. The one-dimensional heat equation provides a mathematical framework for modeling heat diffusion along a rod.

In practical applications, obtaining temperature measurements at every spatial location and time can be expensive or impractical. Measurements may also be limited to fixed sensor locations and affected by observation noise. Standard neural networks rely on available training data and may struggle to make accurate and physically consistent predictions under these conditions.

This project investigates whether incorporating physical knowledge into neural networks can improve temperature predictions under limited and noisy data conditions.

Specifically, the project compares four model variants for predicting temperature distributions governed by the one-dimensional heat equation:

- Standard Neural Network (NN).
- Neural Network with initial and boundary condition constraints (NN + IC/BC).
- Physics-Informed Neural Network (PINN).
- Physics-only PINN without labeled temperature observations.

The comparison investigates the individual contributions of labeled observations, initial and boundary conditions, and governing physical equations.

The project also examines how the performance of physics-informed models changes when the assumed physical parameters are incorrect or when the relative importance of the data loss is varied during training.

## 2. Scientific Motivation

Accurate temperature prediction is important in several scientific and engineering applications, including:

- Thermal management of electronic devices.
- Battery thermal management.
- Industrial manufacturing processes.
- Energy systems and heat exchangers.
- Material processing and thermal analysis.

Traditional data-driven models learn relationships from observed data without explicitly enforcing the underlying physical laws. As a result, their predictions may become inaccurate or physically inconsistent when training data is limited, noisy, or unevenly distributed.

Physics-Informed Neural Networks address this challenge by incorporating governing physical equations into the learning process. This allows the model to use both observed temperature data and existing physical knowledge.

However, incorporating physical constraints does not necessarily guarantee improved predictions under every condition. Model performance may depend on the accuracy of the governing physical assumptions, the quality of the observations, and the balance between different components of the training objective.

For example, an incorrectly specified thermal diffusivity may introduce a conflict between the observed temperature data and the governing equation used during training. Similarly, assigning excessive importance to noisy observations may reduce the benefits of physics-based regularization.

The scientific motivation behind this project is therefore to investigate both the advantages and limitations of physics-informed learning.

The study focuses on five complementary aspects:

- Data efficiency under limited labeled observations.
- Spatial generalization beyond observed sensor locations.
- Physical consistency with the governing heat equation.
- Robustness to noisy temperature measurements.
- Sensitivity to incorrect physical parameters and loss-function weighting.

By examining these aspects, the project aims to provide a more comprehensive understanding of when and why physics-informed learning is beneficial.

## 3. Research Questions

This project aims to answer the following research questions:

1. Does a PINN provide more accurate temperature predictions than a standard NN when labeled observations are limited?

2. How does the number of labeled observations affect the prediction accuracy and data efficiency of the different model variants?

3. How does the spatial distribution of temperature measurements, including random sampling and fixed-sensor sampling, influence model performance?

4. Can physics-informed models generalize more accurately to unobserved spatial locations?

5. How much improvement can be achieved by incorporating initial and boundary conditions alone, and what additional contribution is provided by the PDE residual constraint?

6. Can a physics-only PINN accurately approximate the temperature field without labeled temperature observations when the governing equation and associated conditions are known?

7. How robust are the different model variants to noisy temperature observations?

8. How does misspecification of thermal diffusivity affect the prediction accuracy and physical consistency of a PINN?

9. How does changing the relative weight of the supervised data loss affect PINN performance under clean and noisy observation conditions?

10. Can increasing the data-loss weight help compensate for an incorrectly specified physical parameter?

11. What are the trade-offs between prediction accuracy, physical consistency, and computational cost when incorporating physical constraints into neural network training?

## 4. Research Objectives

The main objectives of this project are:

- Compare the performance of standard NN, NN + IC/BC, PINN, and physics-only PINN models using a common heat equation benchmark.

- Investigate model performance under different labeled-data budgets, including 50, 100, 500, and 1,000 randomly distributed observations.

- Compare randomly distributed observations with fixed-location sensor measurements.

- Evaluate the ability of the models to predict temperatures at unobserved spatial locations.

- Investigate the contribution of initial and boundary conditions independently of the PDE residual constraint.

- Evaluate the ability of a physics-only PINN to approximate the temperature field without supervised temperature measurements.

- Assess model robustness under clean observations and Gaussian noise levels of 5% and 10%.

- Investigate the sensitivity of PINN predictions to incorrectly specified thermal diffusivity.

- Examine the influence of different data-loss weights on the balance between supervised observations and physics-based constraints.

- Investigate whether increasing the data-loss weight can compensate for errors in the assumed physical model.

- Evaluate prediction accuracy, spatial generalization, physical consistency, and computational cost.

- Identify the advantages, limitations, and practical considerations associated with physics-informed learning.

## 5. Background and Related Work

### 5.1 Standard Neural Networks

Standard neural networks learn patterns and relationships from available training data. In this project, a multilayer perceptron (MLP) takes spatial position and time as inputs and predicts the corresponding temperature.

The standard neural network is trained by minimizing the difference between predicted and observed temperatures.

Although neural networks can approximate complex relationships, their performance depends on the quantity, quality, and spatial distribution of training data.

Standard neural networks do not explicitly enforce the physical laws governing heat transfer. Consequently, accurate predictions at observed locations do not necessarily guarantee accurate predictions at unobserved locations or consistency with the governing heat equation.

The standard NN serves as the primary data-driven baseline in this project.

### 5.2 Neural Networks with Initial and Boundary Conditions

Initial and boundary conditions provide important information about the physical behavior of a system.

For the selected heat equation benchmark, the initial condition specifies the temperature distribution at the beginning of the simulation, while the boundary conditions specify the temperature at the endpoints of the rod.

A neural network can incorporate these conditions as additional terms in its training objective without explicitly enforcing the governing partial differential equation.

The NN + IC/BC model extends the standard neural network by incorporating initial and boundary condition penalties into the supervised data loss.

This intermediate model is included as an ablation study to distinguish the contribution of initial and boundary conditions from the additional contribution of the PDE residual constraint.

Comparing the standard NN, NN + IC/BC, and PINN provides a more informative evaluation of the different sources of physical knowledge used during training.

### 5.3 Physics-Informed Neural Networks

Physics-Informed Neural Networks incorporate physical laws into the training process through additional terms in the loss function.

Raissi et al. (2019) presented a framework for using PINNs to solve forward and inverse problems involving partial differential equations. Their approach combines observed data with constraints derived from governing physical equations.

Karniadakis et al. (2021) discussed how integrating physical knowledge with machine learning can support scientific modeling, particularly when experimental observations are limited.

In this project, the PINN training objective combines:

- Supervised temperature data loss.
- PDE residual loss.
- Initial condition loss.
- Boundary condition loss.

Automatic differentiation is used to calculate the spatial and temporal derivatives required by the governing heat equation.

The PDE residual provides an additional training signal at collocation points, including locations where labeled temperature observations are unavailable.

This formulation motivates the investigation of whether physical constraints can improve prediction accuracy, data efficiency, and spatial generalization.

### 5.4 Physics-Only Learning

Physics-informed learning also provides the opportunity to approximate solutions to governing differential equations without relying on labeled solution observations.

The physics-only PINN included in this project removes the supervised temperature data loss and learns using:

- The governing heat equation.
- Initial conditions.
- Boundary conditions.

This model is included as a zero-label reference baseline to investigate how much information can be obtained from the known physical formulation alone.

The analytical reference dataset is still used for evaluation, but labeled temperature observations do not contribute to the physics-only training objective.

This experiment is particularly relevant when the governing physical equations are available but obtaining experimental measurements is difficult or expensive.

However, its performance depends on the availability and accuracy of the governing equation and associated conditions.

### 5.5 Robustness to Noisy Observations

Real-world temperature measurements may contain noise due to sensor inaccuracies, environmental disturbances, or measurement limitations.

Data-driven neural networks may learn undesirable variations in noisy observations, particularly when only a limited number of labeled measurements are available.

Physical constraints can provide an additional source of information that is independent of individual noisy temperature measurements.

This motivates the investigation of whether physics-informed models exhibit improved robustness compared with purely data-driven models.

The project evaluates the standard NN, NN + IC/BC, and PINN using fixed-sensor observations under three noise configurations:

- Clean observations (0% noise).
- Gaussian noise at the 5% level.
- Gaussian noise at the 10% level.

The noise levels are defined relative to the standard deviation of the analytical reference temperature field.

Model predictions are evaluated against the clean analytical solution to assess how observation noise affects generalization and prediction accuracy.

### 5.6 Thermal Diffusivity Misspecification

Physics-informed learning relies on assumptions about the governing physical system.

In practical scientific applications, physical parameters may be uncertain, estimated from incomplete measurements, or incorrectly specified.

For the one-dimensional heat equation, thermal diffusivity determines the rate at which heat propagates through the material.

An incorrect thermal diffusivity in the PDE residual may cause the PINN to enforce physical behavior that differs from the true temperature evolution.

The project investigates this issue by varying the thermal diffusivity used in the PINN training objective while keeping the analytical reference dataset unchanged.

The true reference diffusivity is 0.1, while the evaluated PDE diffusivity values include:

- 0.05
- 0.08
- 0.09
- 0.10
- 0.11
- 0.12
- 0.20

These experiments examine the sensitivity of physics-informed learning to deviations from the correct governing physical parameter.

This analysis helps assess whether the benefits of incorporating physical knowledge depend on the accuracy of that knowledge.

### 5.7 Loss-Function Weighting and Optimization Challenges

Physics-Informed Neural Networks optimize multiple loss components simultaneously.

The relative importance assigned to the supervised data loss and the physics-based losses can influence the resulting model predictions and training behavior.

Wang et al. (2021) investigated gradient-related training difficulties that can arise when balancing different components of the physics-informed loss function.

Their work highlights optimization challenges that may occur when different loss components contribute gradients with substantially different magnitudes.

In this project, data-loss weight sensitivity experiments are conducted using the following weights:

- 0.1
- 1
- 10
- 100

These configurations are evaluated under clean and noisy observation conditions while retaining the remaining loss weights at their baseline values.

Increasing the data-loss weight emphasizes agreement with observed temperatures, while reducing it gives relatively greater importance to the physics-based constraints.

The project also investigates whether increasing the data-loss weight can help compensate for an incorrectly specified thermal diffusivity.

These experiments provide insight into the balance between observed data and physical knowledge, particularly when either source of information is imperfect.

## 6. Methodology Justification

### 6.1 Selection of the Heat Equation Benchmark

The one-dimensional heat equation is selected as a benchmark because it represents a fundamental physical process and has a known analytical solution under the selected initial and boundary conditions.

The governing equation is:

∂u/∂t = α ∂²u/∂x²

where:

- u(x, t) represents temperature at spatial position x and time t.
- α represents thermal diffusivity.

The normalized spatial and temporal domains are both defined over [0, 1].

The selected initial condition is:

u(x, 0) = sin(πx)

The boundary conditions are:

u(0, t) = 0

u(1, t) = 0

Under these conditions, the analytical solution is:

u(x, t) = exp(-απ²t) sin(πx)

The analytical solution provides a reliable reference for generating synthetic temperature data and evaluating model predictions.

The benchmark therefore enables controlled experiments without requiring external temperature datasets.

### 6.2 Controlled Model Comparison

The experimental comparison uses a shared multilayer perceptron architecture, consistent initialization strategies, and a common default optimizer schedule across the model variants.

The primary differences between the models are their training objectives and the physical constraints incorporated during training.

| Model | Temperature Data | Initial Conditions | Boundary Conditions | PDE Residual |
| --- | --- | --- | --- | --- |
| Standard NN | Yes | No | No | No |
| NN + IC/BC | Yes | Yes | Yes | No |
| PINN | Yes | Yes | Yes | Yes |
| Physics-only PINN | No | Yes | Yes | Yes |

This design supports a systematic investigation of the contribution of different sources of information.

The comparison between the standard NN and NN + IC/BC investigates the effect of incorporating initial and boundary conditions.

The comparison between NN + IC/BC and PINN investigates the additional contribution of the governing PDE residual.

The physics-only PINN provides a reference for evaluating the information available from the governing equation and associated conditions without supervised temperature observations.

### 6.3 Data Availability and Spatial Generalization

The analytical reference dataset consists of 10,000 spatial and temporal samples generated on a 100 × 100 grid.

The dataset is divided into a training pool, validation set, random test set, and spatial test set.

The experiments consider two labeled observation patterns:

- Randomly distributed observations.
- Observations collected from five fixed spatial sensor locations.

Random observations are evaluated using labeled-data budgets of 50, 100, 500, and 1,000 samples.

Fixed-sensor observations are evaluated using labeled-data budgets of 50 and 100 samples.

The spatial test set contains all temporal observations at ten held-out spatial locations.

These locations are excluded from labeled training observations.

This design enables the evaluation of whether incorporating physical constraints improves generalization beyond directly observed spatial locations.

### 6.4 Noise Robustness Evaluation

The noise robustness experiments investigate model performance when labeled temperature observations are affected by measurement noise.

Gaussian noise is applied to the labeled training observations using consistent noise realizations for matched experiments.

The validation and test datasets retain the clean analytical reference temperatures.

This controlled setup helps distinguish the influence of noisy training observations from changes in the underlying physical system.

### 6.5 Physics Misspecification and Loss-Weight Sensitivity

The extended PINN experiments deliberately vary the thermal diffusivity used in the PDE residual while preserving the true analytical reference diffusivity.

This makes it possible to investigate the consequences of enforcing an inaccurate physical parameter.

Additional experiments vary the supervised data-loss weight under different observation noise levels.

Combined experiments investigate whether increasing the importance of observed temperature data can compensate for misspecified physics.

These experiments extend the benchmark beyond a comparison under ideal physical assumptions and provide insight into the reliability of physics-informed learning when available physical knowledge is imperfect.

### 6.6 Experimental Scope

The original benchmark consists of 17 training experiments.

The final integrated experimental study extends the benchmark with additional NN + IC/BC configurations, noise robustness experiments, and PINN sensitivity studies.

The final repository contains 52 saved training metrics files.

| Experiment Category | Count |
| --- | ---: |
| Standard NN | 8 |
| NN + IC/BC | 8 |
| Original supervised PINN | 7 |
| Physics-only PINN | 1 |
| Thermal diffusivity sensitivity PINN | 14 |
| Data-loss weight and noise sensitivity PINN | 12 |
| Combined diffusivity and data-loss weight PINN | 2 |
| Total | 52 |

The extended three-model comparison consists of eight supervised experimental scenarios for each of the three supervised model variants, together with one physics-only reference baseline.

Sensitivity configurations are analyzed separately from the primary supervised comparisons.

Some sensitivity configurations repeat baseline parameters under different experiment names and should not be interpreted as independent random-seed trials.

### 6.7 Evaluation Criteria

Model performance is assessed using the following evaluation criteria:

| Evaluation Criterion | Purpose |
| --- | --- |
| Relative L2 error | Measures prediction accuracy against the analytical solution |
| Temporal accuracy | Measures prediction accuracy across different time steps |
| Spatial generalization | Evaluates predictions at held-out spatial locations |
| PDE residual L2 norm | Measures consistency with the governing heat equation |
| Noise robustness | Evaluates prediction accuracy under noisy observations |
| Parameter sensitivity | Evaluates the effect of incorrect thermal diffusivity |
| Loss-weight sensitivity | Evaluates the balance between data and physics-based constraints |
| Training time | Provides a descriptive measure of training cost |
| Inference time | Provides a descriptive measure of prediction cost |

The experiments were conducted using different hardware platforms, including CPU, CUDA, and Apple MPS.

Consequently, recorded training and inference times are interpreted as descriptive measurements rather than controlled computational efficiency comparisons.

Detailed experimental configurations, execution instructions, evaluation procedures, and reproducibility limitations are provided in the [Reproducibility Guide](reproducibility_guide.md).

## 7. Expected Research Contributions

This project aims to provide a controlled experimental investigation of the benefits and limitations of incorporating physical knowledge into neural networks for heat equation modeling.

The expected research contributions include:

- A comparative evaluation of purely data-driven, partially physics-constrained, and fully physics-informed neural network models.

- An investigation of data efficiency under different labeled observation budgets.

- An assessment of spatial generalization under random and fixed-sensor observation patterns.

- An ablation study distinguishing the contribution of initial and boundary conditions from the governing PDE residual constraint.

- An evaluation of physics-only learning without supervised temperature observations.

- An investigation of model robustness to noisy temperature measurements.

- A sensitivity analysis of physics-informed learning under incorrectly specified thermal diffusivity.

- An evaluation of how data-loss weighting affects the balance between physical constraints and observed measurements.

- A reproducible analytical benchmark for investigating the advantages and limitations of physics-informed learning.

The study is intended to provide insight into the conditions under which incorporating physical knowledge is beneficial, as well as the challenges that arise when observations or physical assumptions are imperfect.

## 8. References

1. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).
   Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.
   Journal of Computational Physics, 378, 686–707.
   https://doi.org/10.1016/j.jcp.2018.10.045

2. Karniadakis, G. E., Kevrekidis, I. G., Lu, L., Perdikaris, P., Wang, S., & Yang, L. (2021).
   Physics-informed machine learning.
   Nature Reviews Physics, 3, 422–440.
   https://doi.org/10.1038/s42254-021-00314-5

3. Wang, S., Teng, Y., & Perdikaris, P. (2021).
   Understanding and mitigating gradient flow pathologies in physics-informed neural networks.
   SIAM Journal on Scientific Computing, 43(5), A3055–A3081.
   https://doi.org/10.1137/20M1318043
