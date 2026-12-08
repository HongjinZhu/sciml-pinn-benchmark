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

The project also examines how the performance of physics-informed models changes when the assumed physical parameters are incorrect or when the relative importance of the data loss is varied across experimental configurations.

---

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
- Spatial and temporal generalization beyond directly observed measurements.
- Physical consistency with the governing heat equation.
- Robustness to noisy temperature measurements.
- Sensitivity to incorrect physical parameters and loss-function weighting.

By examining these aspects, the project aims to provide a comprehensive understanding of when and why physics-informed learning is beneficial.

---

## 3. Research Questions

The primary research question is:

**How do the amount and spatial distribution of training data affect the accuracy and generalization of standard and physics-informed neural networks?**

To investigate this question, the project addresses the following specific research questions:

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

11. How does incorporating physical constraints affect prediction accuracy and physical consistency, and what computational considerations arise during model training?

---

## 4. Research Objectives

The research objectives are organized around four primary areas.

### 4.1 Data Scarcity and Data Efficiency

- Compare the prediction accuracy of standard NN, NN + IC/BC, and PINN models under different labeled-data budgets.
- Investigate model performance using 50, 100, 500, and 1,000 randomly distributed observations.
- Evaluate fixed-sensor configurations using 50 and 100 labeled observations.
- Investigate whether a physics-only PINN can approximate the temperature field without supervised temperature measurements.

### 4.2 Spatial and Temporal Generalization

- Compare randomly distributed observations with fixed-location sensor measurements.
- Evaluate the ability of the models to predict temperatures at unobserved spatial locations.
- Examine how prediction errors evolve across different time steps.
- Investigate whether physical constraints improve generalization beyond directly observed measurements.

### 4.3 Noise Robustness

- Evaluate model performance under clean observations and Gaussian noise levels of 5% and 10%.
- Compare the robustness of standard NN, NN + IC/BC, and PINN models.
- Investigate how the relative weighting of supervised data influences PINN performance when observations are noisy.

### 4.4 Model Performance and Physics Sensitivity

- Evaluate prediction accuracy and physical consistency using a common analytical benchmark.
- Investigate the contribution of initial and boundary conditions independently of the PDE residual constraint.
- Examine the sensitivity of PINN predictions to incorrectly specified thermal diffusivity.
- Evaluate the influence of different data-loss weights on the balance between supervised observations and physics-based constraints.
- Investigate whether increasing the data-loss weight can compensate for errors in the assumed physical model.
- Document computational requirements and the limitations of comparing runtimes across different hardware platforms.
- Identify the advantages, limitations, and practical considerations associated with physics-informed learning.

---

## 5. Background and Related Work

### 5.1 Standard Neural Networks

Standard neural networks learn patterns and relationships from available training data. In this project, a multilayer perceptron (MLP) takes spatial position and time as inputs and predicts the corresponding temperature.

The standard neural network is trained by minimizing the mean squared error between predicted and observed temperatures.

Although neural networks can approximate complex relationships, their performance depends on the quantity, quality, and spatial distribution of training data.

Standard neural networks do not explicitly enforce the physical laws governing heat transfer. Consequently, accurate predictions at observed locations do not necessarily guarantee accurate predictions at unobserved locations or consistency with the governing heat equation.

The standard NN serves as the primary data-driven baseline in this project.

### 5.2 Neural Networks with Initial and Boundary Conditions

Initial and boundary conditions provide important information about the physical behavior of a system.

For the selected heat equation benchmark, the initial condition specifies the temperature distribution at the beginning of the simulation, while the boundary conditions specify the temperature at the endpoints of the rod.

A neural network can incorporate these conditions as additional terms in its training objective without explicitly enforcing the governing partial differential equation.

The NN + IC/BC model extends the standard neural network by incorporating initial and boundary condition penalties alongside the supervised data loss.

This intermediate model is included as an ablation study to distinguish the contribution of initial and boundary conditions from the additional contribution of the PDE residual constraint.

Comparing the standard NN, NN + IC/BC, and PINN provides a more informative evaluation of the different sources of physical knowledge used during training.

### 5.3 Physics-Informed Neural Networks

Physics-Informed Neural Networks incorporate physical laws into the training process through additional terms in the loss function.

Raissi et al. (2019) [1] presented a framework for using PINNs to solve forward and inverse problems involving partial differential equations. Their approach incorporates constraints derived from governing physical equations into neural network training.

This framework provides the foundation for the PINN formulation used in this project.

Karniadakis et al. (2021) [2] discussed how integrating physical knowledge with machine learning can support scientific modeling, particularly when experimental observations are limited.

Their work motivates the investigation of physics-informed learning under different levels of data availability.

In this project, the supervised PINN training objective combines:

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

The analytical reference dataset is still used for benchmark information and evaluation, but labeled temperature observations do not contribute to the physics-only training objective.

This experiment is particularly relevant when the governing physical equations are available but obtaining experimental measurements is difficult or expensive.

However, its performance depends on the availability, completeness, and accuracy of the governing equation and associated conditions.

### 5.5 Robustness to Noisy Observations

Real-world temperature measurements may contain noise due to sensor inaccuracies, environmental disturbances, or measurement limitations.

Data-driven neural networks may learn undesirable variations in noisy observations, particularly when only a limited number of labeled measurements are available.

Physical constraints can provide an additional source of information that is independent of individual noisy temperature measurements.

This motivates the investigation of whether physics-informed models exhibit improved robustness compared with purely data-driven models.

The project evaluates the standard NN, NN + IC/BC, and PINN using 100 fixed-sensor observations under three noise configurations:

- Clean observations (0% noise).
- Gaussian noise at the 5% level.
- Gaussian noise at the 10% level.

The noise levels are defined relative to the standard deviation of the analytical reference temperature field.

Noise is applied only to labeled training observations. Model predictions are evaluated against the clean analytical solution to assess how observation noise affects generalization and prediction accuracy.

### 5.6 Thermal Diffusivity Misspecification

Physics-informed learning relies on assumptions about the governing physical system.

In practical scientific applications, physical parameters may be uncertain, estimated from incomplete measurements, or incorrectly specified.

For the one-dimensional heat equation, thermal diffusivity determines how rapidly temperature differences are smoothed through the material.

An incorrect thermal diffusivity in the PDE residual may cause the PINN to enforce physical behavior that differs from the true temperature evolution.

The project investigates this issue by varying the thermal diffusivity used in the PINN training objective while keeping the analytical reference dataset unchanged.

The true reference diffusivity is 0.1.

The evaluated PDE diffusivity values are:

| PDE Diffusivity | Relative to True Diffusivity |
| --- | --- |
| 0.05 | 0.5x |
| 0.08 | 0.8x |
| 0.09 | 0.9x |
| 0.10 | 1.0x |
| 0.11 | 1.1x |
| 0.12 | 1.2x |
| 0.20 | 2.0x |

These configurations are evaluated using 100 labeled observations under both random and fixed-sensor sampling.

The analytical temperature values, validation targets, and test targets retain the true thermal diffusivity.

This analysis helps assess whether the benefits of incorporating physical knowledge depend on the accuracy of that knowledge.

### 5.7 Loss-Function Weighting and Optimization Challenges

Physics-Informed Neural Networks optimize multiple loss components simultaneously.

The relative importance assigned to the supervised data loss and the physics-based losses can influence the resulting model predictions and training behavior.

Wang et al. (2021) [3] investigated gradient-related training difficulties that can arise when balancing different components of the physics-informed loss function.

Their work highlights optimization challenges that may occur when different loss components contribute gradients with substantially different magnitudes.

In this project, data-loss weight sensitivity experiments are conducted using the following weights:

- 0.1
- 1
- 10
- 100

These configurations are evaluated using 100 fixed-sensor observations under clean, 5% noisy, and 10% noisy observation conditions.

The PDE, initial condition, and boundary condition loss weights remain fixed at 1.0.

Increasing the data-loss weight emphasizes agreement with observed temperatures, while reducing it gives relatively greater importance to the physics-based constraints.

The project also investigates whether increasing the data-loss weight can help compensate for an incorrectly specified thermal diffusivity.

For this combined sensitivity study, the PDE diffusivity is set to 0.11, representing a 10% overestimation of the true diffusivity, and additional data-loss weights of 10 and 100 are evaluated.

These experiments provide insight into the balance between observed data and physical knowledge, particularly when either source of information is imperfect.

### 5.8 Adaptive Sampling and Loss Weighting

The selection of collocation points and the relative weighting of loss components are important considerations in physics-informed learning.

Wu et al. (2023) [4] examined uniform and residual-based adaptive sampling strategies for physics-informed neural networks. Their study motivates further investigation of how the distribution of collocation points influences model accuracy and training efficiency.

Chen et al. (2026) [5] investigated self-adaptive weighting and sampling techniques for physics-informed neural networks, providing additional motivation for studying the interaction between sampling strategies and loss-function weighting.

The current project uses periodic resampling of physics constraint points and fixed loss weights within each experimental configuration.

The data-loss weight sensitivity experiments compare different fixed weights rather than implementing adaptive weighting during training.

Adaptive loss weighting and residual-based adaptive sampling represent potential directions for future research.

---

## 6. Methodology Justification

### 6.1 Selection of the Heat Equation Benchmark

The one-dimensional heat equation is selected as a benchmark because it represents a fundamental physical process and has a known analytical solution under the selected initial and boundary conditions.

The benchmark models heat diffusion along a one-dimensional rod with constant thermal diffusivity and no internal heat sources.

The governing equation is:

```math
\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}
```

where:

- `u(x,t)` represents temperature at spatial position x and time t.
- `x` represents spatial position.
- `t` represents time.
- `α` represents thermal diffusivity.

The normalized spatial and temporal domains are:

```math
x \in [0,1], \qquad t \in [0,1]
```

The true thermal diffusivity is:

```math
\alpha = 0.1
```

The selected initial condition is:

```math
u(x,0) = \sin(\pi x)
```

The boundary conditions are:

```math
u(0,t) = u(1,t) = 0
```

Under these conditions, the analytical solution is:

```math
u(x,t) = e^{-\alpha\pi^2t}\sin(\pi x)
```

The analytical solution describes the gradual decay of the initial temperature profile while maintaining zero temperature at both endpoints of the rod.

It provides a reliable reference for generating synthetic temperature data and evaluating model predictions.

The DeepXDE heat equation example [6] provides an additional reference for formulating physics-informed learning problems involving the one-dimensional heat equation.

The selected benchmark enables systematic experiments without requiring external temperature datasets.

### 6.2 Controlled Model Comparison

The experimental comparison uses a shared multilayer perceptron architecture, consistent initialization strategies, and a common default optimizer schedule across the model variants.

The architecture consists of four hidden layers with 50 neurons per layer, Tanh activation functions in the hidden layers, and a scalar temperature output.

The primary differences between the models are their training objectives and the physical constraints incorporated during training.

| Model | Labeled Temperature Data | Initial Conditions | Boundary Conditions | PDE Residual |
| --- | --- | --- | --- | --- |
| Standard NN | Yes | No | No | No |
| NN + IC/BC | Yes | Yes | Yes | No |
| PINN | Yes | Yes | Yes | Yes |
| Physics-only PINN | No | Yes | Yes | Yes |

This design supports a systematic investigation of the contribution of different sources of information.

The comparison between the standard NN and NN + IC/BC investigates the effect of incorporating initial and boundary conditions.

The comparison between NN + IC/BC and PINN investigates the additional contribution of the governing PDE residual.

The physics-only PINN provides a reference for evaluating the information available from the governing equation and associated conditions without supervised temperature observations.

The supervised models use matching labeled observations, evaluation splits, and noise realizations for corresponding experimental configurations.

### 6.3 Data Availability and Spatial Generalization

The analytical reference dataset consists of 10,000 spatial and temporal samples generated on a uniform 100 × 100 grid.

The dataset is divided into the following components:

| Dataset Component | Number of Samples |
| --- | ---: |
| Training pool | 7,000 |
| Validation set | 1,000 |
| Random test set | 1,000 |
| Spatial test set | 1,000 |
| Total | 10,000 |

The experiments consider two labeled observation patterns:

- Randomly distributed observations.
- Observations collected from five fixed spatial sensor locations.

Random observations are evaluated using labeled-data budgets of 50, 100, 500, and 1,000 samples.

Fixed-sensor observations are evaluated using labeled-data budgets of 50 and 100 samples.

The spatial test set contains all 100 temporal observations at ten held-out interior spatial locations.

These locations are excluded from labeled training observations.

The same validation and test sets are used across the matched experimental configurations.

This design enables the evaluation of whether incorporating physical constraints improves generalization beyond directly observed spatial locations.

Temporal relative L2 errors are also evaluated across the held-out spatial locations to examine how prediction accuracy changes over time.

### 6.4 Noise Robustness Evaluation

The noise robustness experiments investigate model performance when labeled temperature observations are affected by measurement noise.

Gaussian noise is applied to 100 fixed-sensor training observations using consistent noise realizations for matched experiments.

The evaluated noise levels are 0%, 5%, and 10% of the standard deviation of the analytical reference temperature field.

The validation and test datasets retain the clean analytical reference temperatures.

This setup helps distinguish the influence of noisy training observations from changes in the underlying physical system.

### 6.5 Physics Misspecification and Loss-Weight Sensitivity

The extended PINN experiments deliberately vary the thermal diffusivity used in the PDE residual while preserving the true analytical reference diffusivity of 0.1.

This makes it possible to investigate the consequences of enforcing an inaccurate physical parameter.

Additional experiments vary the supervised data-loss weight under different observation noise levels.

Combined experiments investigate whether increasing the importance of observed temperature data can partially compensate for misspecified physics.

These experiments extend the benchmark beyond a comparison under ideal physical assumptions and provide insight into the reliability of physics-informed learning when available physical knowledge is imperfect.

### 6.6 Experimental Scope

The final experimental study consists of a core model comparison and additional PINN sensitivity experiments.

The core comparison evaluates three supervised model variants across eight experimental scenarios, together with one physics-only PINN baseline.

| Training Scenario | Labeled Observations | Noise | Standard NN | NN + IC/BC | PINN |
| --- | ---: | ---: | --- | --- | --- |
| Random sampling | 50 | 0% | Yes | Yes | Yes |
| Random sampling | 100 | 0% | Yes | Yes | Yes |
| Random sampling | 500 | 0% | Yes | Yes | Yes |
| Random sampling | 1,000 | 0% | Yes | Yes | Yes |
| Fixed sensors | 50 | 0% | Yes | Yes | Yes |
| Fixed sensors | 100 | 0% | Yes | Yes | Yes |
| Fixed sensors | 100 | 5% | Yes | Yes | Yes |
| Fixed sensors | 100 | 10% | Yes | Yes | Yes |
| Physics-only | 0 | N/A | — | — | Yes |

The core experimental configurations are summarized below.

| Core Experiment Category | Count |
| --- | ---: |
| Standard NN | 8 |
| NN + IC/BC | 8 |
| Supervised PINN | 8 |
| Physics-only PINN | 1 |
| Total core configurations | 25 |

The additional PINN sensitivity experiments investigate incorrect thermal diffusivity, data-loss weighting under different noise conditions, and the combined effect of incorrect physics and increased data-loss weights.

| Additional Experiment Category | Count |
| --- | ---: |
| Thermal diffusivity misspecification | 12 |
| Data-loss weight and noise sensitivity | 9 |
| Combined diffusivity and data-loss weighting | 2 |
| Total additional configurations | 23 |

The complete experimental inventory is summarized below.

| Experimental Category | Count |
| --- | ---: |
| Core experimental configurations | 25 |
| Additional distinct sensitivity configurations | 23 |
| Total distinct experimental configurations | 48 |
| Baseline-configuration reruns | 4 |
| Total saved training metrics files | 52 |

The distinction between 48 experimental configurations and 52 saved metrics files accounts for baseline configurations repeated under different experiment names.

The correctly specified diffusivity runs and unit-weight data-loss runs serve as reference configurations within the sensitivity studies.

The unit-weight PINN with 10% observation noise is included in the core comparison and is not counted again as an additional distinct sensitivity configuration.

All experiments use one model random seed per configuration. Baseline-configuration reruns should not be interpreted as independent random-seed trials.

### 6.7 Evaluation Criteria

Model performance is assessed using the following evaluation criteria:

| Evaluation Criterion | Purpose |
| --- | --- |
| Relative L2 error | Measures prediction accuracy against the analytical solution |
| Temporal relative L2 error | Measures prediction accuracy across different time steps |
| Spatial relative L2 error | Evaluates predictions at held-out spatial locations |
| PDE residual L2 norm | Measures consistency with the governing heat equation |
| Data efficiency | Evaluates model performance across labeled-data budgets |
| Noise robustness | Evaluates prediction accuracy under noisy observations |
| Parameter sensitivity | Evaluates the effect of incorrect thermal diffusivity |
| Loss-weight sensitivity | Evaluates the balance between data and physics-based constraints |

The primary prediction accuracy metric is relative L2 error:

```math
\text{Relative L2 Error} = \frac{\|\hat{u}-u\|_2}{\|u\|_2}
```

where the predicted and analytical temperatures are evaluated at the same reference points.

Physical consistency is evaluated using the governing heat equation residual:

```math
r(x,t) = \frac{\partial \hat{u}}{\partial t} - \alpha \frac{\partial^2 \hat{u}}{\partial x^2}
```

The PDE residual L2 norm is evaluated on the full reference grid containing 10,000 points.

For the thermal diffusivity misspecification experiments, physical consistency is evaluated against the true governing equation using the reference diffusivity of 0.1.

Lower relative L2 errors and PDE residual norms indicate better prediction accuracy and physical consistency, respectively.

Training and inference times are also recorded in the experimental artifacts.

However, the experiments were conducted using different hardware platforms, including CPU, CUDA, and Apple MPS, and some inference measurements use different numbers of evaluation points.

Consequently, recorded runtimes are interpreted as descriptive measurements rather than controlled computational efficiency comparisons.

Detailed experimental configurations, execution instructions, evaluation procedures, and reproducibility limitations are provided in the [Reproducibility Guide](reproducibility_guide.md).

---

## 7. Research Contributions and Key Findings

### 7.1 Research Contributions

This project provides an experimental investigation of the benefits and limitations of incorporating physical knowledge into neural networks for heat equation modeling.

The main research contributions include:

- A comparative evaluation of purely data-driven, partially physics-constrained, and fully physics-informed neural network models.
- An investigation of data efficiency under different labeled observation budgets.
- An assessment of spatial generalization under random and fixed-sensor observation patterns.
- An evaluation of prediction accuracy across different time steps.
- An ablation study distinguishing the contribution of initial and boundary conditions from the governing PDE residual constraint.
- An evaluation of physics-only learning without supervised temperature observations.
- An investigation of model robustness to noisy temperature measurements.
- A sensitivity analysis of physics-informed learning under incorrectly specified thermal diffusivity.
- An evaluation of how data-loss weighting affects the balance between physical constraints and observed measurements.
- An analytical benchmark with documented training configurations, saved experimental artifacts, and evaluation procedures.

### 7.2 Data Efficiency and Spatial Generalization

The experimental results demonstrate that incorporating correct physical knowledge can substantially improve prediction accuracy under limited labeled observations.

For the clean fixed-sensor benchmark with 100 labeled observations, the following spatial relative L2 errors are obtained:

| Model | Spatial Relative L2 Error |
| --- | ---: |
| Standard NN | 4.8657% |
| NN + IC/BC | 0.1051% |
| PINN | 0.0205% |

The standard NN spatial error is approximately 237 times the PINN spatial error.

The NN + IC/BC results demonstrate the contribution of initial and boundary conditions, particularly when observations are restricted to fixed spatial locations.

The full PINN further improves prediction accuracy by incorporating the governing PDE residual.

### 7.3 Noise Robustness

The following spatial relative L2 errors are obtained using 100 fixed-sensor observations under different noise conditions:

| Model | Clean | 5% Noise | 10% Noise |
| --- | ---: | ---: | ---: |
| Standard NN | 4.8657% | 14.0372% | 16.4856% |
| NN + IC/BC | 0.1051% | 0.7153% | 1.3355% |
| PINN | 0.0205% | 0.1476% | 0.2881% |

The results demonstrate that initial and boundary condition constraints substantially reduce sensitivity to noisy training observations.

The supervised PINN achieves further improvements by incorporating the governing heat equation.

These findings demonstrate the effectiveness of correct physical constraints in improving robustness under the tested noisy observation conditions.

### 7.4 Physics-Only Learning

The physics-only PINN achieves a spatial relative L2 error of 0.0114% without using labeled temperature observations in its training objective.

This demonstrates that a known governing equation, together with accurate initial and boundary conditions, can provide sufficient information to approximate the temperature field for the selected benchmark.

The result also indicates that additional labeled observations do not necessarily improve accuracy when the physical formulation is already complete and correct.

However, this finding is specific to the selected analytical benchmark and does not imply that labeled observations are unnecessary in more complex scientific applications.

### 7.5 Physical Consistency

The PDE residual L2 norms for the clean fixed-sensor benchmark and physics-only reference are:

| Model | PDE Residual L2 Norm |
| --- | ---: |
| Standard NN | 28.4434 |
| NN + IC/BC | 2.0836 |
| PINN | 0.0636 |
| Physics-only PINN | 0.0598 |

The results demonstrate that incorporating initial and boundary conditions improves physical consistency compared with the standard NN.

The supervised and physics-only PINN models achieve substantially lower PDE residual norms, demonstrating stronger consistency with the governing heat equation.

### 7.6 Sensitivity to Incorrect Physics and Loss Weighting

The sensitivity experiments demonstrate that PINN performance depends on the accuracy of the incorporated physical knowledge and the relative weighting of supervised observations.

Incorrect thermal diffusivity can substantially increase prediction errors, reducing or reversing the advantages of the PINN over data-driven alternatives.

For the tested combined sensitivity configurations, increasing the data-loss weight can partially compensate for incorrectly specified thermal diffusivity.

However, increasing the data-loss weight does not completely eliminate the error introduced by incorrect physical assumptions.

Conversely, when the governing physics is correct and observations are noisy, reducing the relative weight of the supervised data loss can improve prediction accuracy.

These findings highlight the importance of balancing the reliability of observed data against the accuracy of available physical knowledge.

The experiments compare fixed loss weights across different configurations. Adaptive loss weighting during training is not implemented in the current benchmark.

### 7.7 Limitations and Future Research

The findings should be interpreted in the context of the following limitations:

- The benchmark uses a simplified one-dimensional heat equation with constant thermal diffusivity.
- The temperature observations are generated analytically rather than collected from real-world sensors.
- The baseline experiments assume that the governing equation, thermal diffusivity, initial conditions, and boundary conditions are known.
- The experiments use a single model random seed per configuration, so variability across independent training runs is not established.
- Different hardware platforms and inference workloads prevent controlled computational efficiency comparisons.

Future research may investigate:

- Performance when initial conditions are only partially observed.
- Learning under incomplete or uncertain physical information.
- Adaptive loss weighting during training.
- Residual-based adaptive collocation sampling.
- Multiple independent random seeds and uncertainty estimates.
- More complex and higher-dimensional heat transfer problems.

### 7.8 Overall Research Takeaway

The results demonstrate that accurate and complete physical knowledge can substantially reduce dependence on labeled temperature observations.

For the selected benchmark, incorporating the correctly specified governing heat equation improves prediction accuracy, spatial generalization, noise robustness, and physical consistency under the tested baseline conditions.

However, the sensitivity experiments also show that the reliability of physics-informed learning depends on the accuracy of the assumed physical model and the balance between observed data and physical constraints.

The findings apply to the selected analytical benchmark and single-seed experimental configurations. They do not establish universal superiority of physics-informed models across all scientific problems.

---

## 8. References

1. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).
   Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.
   *Journal of Computational Physics*, 378, 686–707.
   https://doi.org/10.1016/j.jcp.2018.10.045

2. Karniadakis, G. E., Kevrekidis, I. G., Lu, L., Perdikaris, P., Wang, S., & Yang, L. (2021).
   Physics-informed machine learning.
   *Nature Reviews Physics*, 3, 422–440.
   https://doi.org/10.1038/s42254-021-00314-5

3. Wang, S., Teng, Y., & Perdikaris, P. (2021).
   Understanding and mitigating gradient flow pathologies in physics-informed neural networks.
   *SIAM Journal on Scientific Computing*, 43(5), A3055–A3081.
   https://doi.org/10.1137/20M1318043

4. Wu, C., Zhu, M., Tan, Q., Kartha, Y., & Lu, L. (2023).
   A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks.
   *Computer Methods in Applied Mechanics and Engineering*, 403, 115671.
   https://doi.org/10.1016/j.cma.2022.115671

5. Chen, W., Howard, A., & Stinis, P. (2026).
   Self-adaptive weighting and sampling for physics-informed neural networks.
   *Machine Learning: Science and Technology*, 7(2), 025050.
   https://doi.org/10.1088/2632-2153/ae556e

6. DeepXDE Documentation.
   Heat equation demo.
   https://deepxde.readthedocs.io/en/stable/demos/pinn_forward/heat.html
   Accessed October 18, 2026.
