# SciML PINN Benchmark

This SciML course project compares a standard neural network (NN) and a
physics-informed neural network (PINN) on a partial differential equation
(PDE) benchmark. We ask whether adding a governing-equation residual to
the training loss improves prediction accuracy when labeled training data
are limited.

The standard NN learns from labeled samples of a reference solution. The
PINN also uses the governing equation during training. We plan to evaluate
both models at the same held-out points against the same reference solution.

## Benchmark setup

- **PDE and domain** — [Add the equation and spatial and temporal domains.]
- **Initial and boundary conditions** — [Add the conditions for the selected problem.]
- **Reference solution** — [Specify the analytical solution or numerical solver.]
- **Evaluation split** — [Specify whether the test set holds out points within
  the domain, later times, or entire PDE cases.]

## Project plan

- [ ] **Generate and preprocess the dataset.** Verify the reference solution
  against the initial and boundary conditions. Save a reproducible
  train/validation/test split and share it with both model teams.
- [ ] **Train the standard NN baseline.** Fit a supervised multilayer
  perceptron on the labeled training samples and save its test predictions.
- [ ] **Train the PINN.** Implement the PDE residual and applicable initial
  and boundary condition losses. Record the labeled samples and collocation
  points used in training.
- [ ] **Compare the models.** Measure RMSE and relative L2 error on the
  shared test set. Plot the reference solution, model predictions, and
  spatial or spatiotemporal errors.
- [ ] **Document and present the results.** Add commands to reproduce the
  dataset, training runs, and figures. Summarize the findings and limitations.
