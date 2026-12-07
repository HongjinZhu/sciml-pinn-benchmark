import numpy as np
import torch
import time


# 1. Prediction Accuracy
def relative_l2_error(y_true, y_pred):
    '''
    Calculates relative L2 error.
    '''
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    denominator = np.linalg.norm(y_true)
    if denominator == 0:
        return np.nan

    return np.linalg.norm(y_pred - y_true) / denominator

#2. Temporal Accuracy
def temporal_relative_l2(U_true, U_pred):
    '''
    Relative L2 error at each time step.
    Return: array with one error per time step.
    '''
    U_true = np.asarray(U_true)
    U_pred = np.asarray(U_pred)

    if U_true.shape != U_pred.shape or U_true.ndim != 2:
        raise ValueError("Expected matching 2D arrays.")

    errors = []

    for i in range(U_true.shape[0]):
        error = relative_l2_error(U_true[i], U_pred[i])
        errors.append(error)
    return np.array(errors)

#3. Spacial Generalization
def spatial_generalization_error(U_true, U_pred, heldout_indices):
    '''
    Relative L2 error at held-out spatial locations.
    '''
    U_true = np.asarray(U_true)
    U_pred = np.asarray(U_pred)

    if U_true.shape != U_pred.shape or U_true.ndim != 2:
        raise ValueError("Expected matching 2D arrays.")

    heldout_indices = np.asarray(heldout_indices, dtype=int)

    true_heldout = U_true[:, heldout_indices]
    pred_heldout = U_pred[:, heldout_indices]

    return relative_l2_error(true_heldout, pred_heldout)

#4. Physical Consistency
def pde_residual_l2_norm(model, coordinates, alpha):
    '''
    Computes PDE residual L2 norm for the 1D heat equation: u_t - alpha * u_xx = 0
    '''
    params = list(model.parameters())
    device = params[0].device if params else torch.device('cpu')

    if not isinstance(coordinates, torch.Tensor):
        coordinates = torch.as_tensor(
            coordinates, dtype=torch.float32
        )

    coordinates = coordinates.detach().clone().to(device)
    coordinates.requires_grad_(True)

    model.eval()

    with torch.enable_grad():
        u = model(coordinates)

        first_derivatives = torch.autograd.grad(
            u,
            coordinates,
            grad_outputs=torch.ones_like(u),
            create_graph=True
        )[0]

        u_x = first_derivatives[:, 0:1]
        u_t = first_derivatives[:, 1:2]

        second_derivatives = torch.autograd.grad(
            u_x,
            coordinates,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True
        )[0]

        u_xx = second_derivatives[:, 0:1]
        residual = u_t - alpha * u_xx

    return torch.linalg.vector_norm(residual).item()

#5. Computational efficiency
def inference_time(model, coordinates):
    '''
    Measures total inference time on test coordinates
    '''
    params = list(model.parameters())
    device = params[0].device if params else torch.device('cpu')

    if not isinstance(coordinates, torch.Tensor):
        coordinates = torch.as_tensor(
            coordinates, dtype=torch.float32
        )

    coordinates = coordinates.to(device)
    model.eval()

    if device.type == 'cuda':
        torch.cuda.synchronize(device)

    start = time.perf_counter()

    with torch.no_grad():
        predictions = model(coordinates)

    if device.type == 'cuda':
        torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - start

    return elapsed, predictions.detach().cpu().numpy()