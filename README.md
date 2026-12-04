# NN vs. PINN for the 1D Heat Equation

This CISC889 project compares a standard neural network (NN) and a
physics-informed neural network (PINN) for predicting temperature along
a one-dimensional rod. We vary the number of labeled observations and
compare randomly distributed measurements with measurements taken at a
few fixed locations. We ask whether incorporating the heat equation
improves accuracy when measurements are scarce and whether it helps the
model predict temperatures at unobserved locations.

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
