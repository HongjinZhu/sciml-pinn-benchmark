# Research Background and Motivation

## 1. Research Problem

Heat transfer is an important physical process that describes how temperature changes across different locations over time. The one-dimensional heat equation provides a mathematical framework for modeling heat diffusion along a rod.

In practical applications, obtaining temperature measurements at every spatial location and time can be expensive or impractical. Standard neural networks rely on available training data and may struggle to make accurate predictions when observations are limited.

This project investigates whether incorporating physical knowledge into a neural network can improve temperature predictions under limited data conditions. Specifically, we compare a standard Neural Network (NN) with a Physics-Informed Neural Network (PINN) for predicting temperature distributions governed by the one-dimensional heat equation.

## 2. Scientific Motivation

Accurate temperature prediction is important in several scientific and engineering applications, including:

- Thermal management of electronic devices.
- Battery thermal management.
- Industrial manufacturing processes.
- Energy systems and heat exchangers.
- Material processing and thermal analysis.

Traditional data-driven models learn relationships from observed data without explicitly enforcing the underlying physical laws. As a result, their predictions may become inaccurate or physically inconsistent when training data is limited.

Physics-Informed Neural Networks address this challenge by incorporating governing physical equations into the learning process. This allows the model to use both observed temperature data and existing physical knowledge.

The motivation behind this project is to investigate whether physics-informed learning provides better prediction accuracy, data efficiency, and physical consistency than a standard neural network.

## 3. Research Questions

This project aims to answer the following research questions:

1. Does a PINN provide more accurate temperature predictions than a standard NN when labeled observations are limited?
2. How does the number of labeled observations affect the performance of both models?
3. How does the spatial distribution of temperature measurements influence prediction accuracy?
4. Can a PINN generalize better to unobserved spatial locations?
5. What are the trade-offs between prediction accuracy, physical consistency, and computational cost?

## 4. Research Objectives

The main objectives of this project are:

- Compare the performance of a standard NN and a PINN using a common heat equation benchmark.
- Investigate model performance under different labeled-data budgets.
- Compare randomly distributed observations with fixed-location sensor measurements.
- Evaluate the ability of both models to predict temperatures at unobserved spatial locations.
- Assess prediction accuracy, physical consistency, and computational efficiency.
- Identify the advantages and limitations of physics-informed learning.

## 5. Background and Related Work

### 5.1 Standard Neural Networks

Standard neural networks learn patterns and relationships from available training data. In this project, a multilayer perceptron (MLP) takes spatial position and time as inputs and predicts the corresponding temperature.

Although neural networks can approximate complex relationships, their performance depends on the quantity, quality, and distribution of training data. They do not explicitly enforce the physical laws governing heat transfer.

### 5.2 Physics-Informed Neural Networks

Physics-Informed Neural Networks incorporate physical laws into the training process through additional terms in the loss function.

Raissi et al. (2019) presented a framework for using PINNs to solve forward and inverse problems involving partial differential equations. Their approach combines observed data with constraints derived from governing physical equations.

Karniadakis et al. (2021) discussed how integrating physical knowledge with machine learning can support scientific modeling, particularly when experimental observations are limited.

However, PINNs also introduce computational and optimization challenges. Wang et al. (2021) investigated gradient-related training difficulties that can arise when balancing different components of the physics-informed loss function.

These studies motivate our comparison of standard and physics-informed neural networks under controlled experimental conditions.

## 6. Methodology Justification

The one-dimensional heat equation is selected as a benchmark because it represents a fundamental physical process and has a known analytical solution under the selected initial and boundary conditions.

The analytical solution provides a reliable reference for generating synthetic temperature data and evaluating model predictions.

The proposed comparison uses the same neural network architecture and labeled observations for both models. The main difference is that the PINN incorporates additional physical constraints during training.

This experimental design helps investigate the contribution of physical knowledge while maintaining comparable model architectures and training observations.

The comparison considers different data availability and observation patterns to evaluate whether physics-informed learning improves prediction accuracy and generalization.

## 7. References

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

