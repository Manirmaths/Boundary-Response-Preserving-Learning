import torch


def compute_output_jacobian(output_fn, theta, task):
    """
    Compute J = dy/dtheta for a given task.
    """
    theta_local = theta.detach().clone().requires_grad_(True)

    def wrapped(th):
        y = output_fn(th, task)
        return y.reshape(-1)

    J = torch.autograd.functional.jacobian(wrapped, theta_local)
    J = J.reshape(-1, theta_local.numel())

    return J.detach()


def sensitive_component(v, J, eps=1e-8):
    """
    Compute P v = J^T (J J^T + eps I)^(-1) J v.
    """

    if J.numel() == 0:
        return torch.zeros_like(v)

    m = J.shape[0]
    eye = torch.eye(m, device=J.device, dtype=J.dtype)

    A = J @ J.T + eps * eye
    rhs = J @ v

    alpha = torch.linalg.solve(A, rhs)
    Pv = J.T @ alpha

    return Pv


def safe_component(v, J, eps=1e-8):
    """
    Compute v_safe = (I - P)v.
    """
    return v - sensitive_component(v, J, eps=eps)


def interference_score(v, J, eps=1e-8):
    """
    Compute ||P v|| / ||v||.
    """

    Pv = sensitive_component(v, J, eps=eps)

    numerator = torch.linalg.norm(Pv)
    denominator = torch.linalg.norm(v) + eps

    return (numerator / denominator).item()


def apply_brpl_update(theta, loss, J_old, lr, eps=1e-8):
    """
    Apply one Boundary-Response Preserving Learning update.
    """

    grad = torch.autograd.grad(loss, theta, create_graph=False)[0]
    v = -grad

    v_safe = safe_component(v, J_old, eps=eps)

    with torch.no_grad():
        theta_new = theta + lr * v_safe

    theta_new.requires_grad_(True)

    return theta_new
