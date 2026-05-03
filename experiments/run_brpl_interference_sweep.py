from pathlib import Path

import torch

from continual.brpl import (
    compute_output_jacobian,
    interference_score,
    apply_brpl_update,
)


RESULT_DIR = Path("results/brpl")
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def train_task_standard(theta, task, loss_fn, lr=1e-3, steps=1000):
    theta = theta.detach().clone().requires_grad_(True)

    for _ in range(steps):
        loss = loss_fn(theta, task)
        grad = torch.autograd.grad(loss, theta)[0]

        with torch.no_grad():
            theta -= lr * grad

        theta.requires_grad_(True)

    return theta.detach()


def train_task_brpl(theta, task, loss_fn, J_old, lr=1e-3, steps=1000, eps=1e-8):
    theta = theta.detach().clone().requires_grad_(True)

    for _ in range(steps):
        loss = loss_fn(theta, task)
        theta = apply_brpl_update(theta, loss, J_old, lr=lr, eps=eps)

    return theta.detach()


def run_single_pair(
    task_i,
    task_j,
    theta0,
    output_fn,
    loss_fn,
    lr=1e-3,
    steps_task1=1000,
    steps_task2=1000,
    eps=1e-8,
):
    theta_i = train_task_standard(
        theta0,
        task_i,
        loss_fn,
        lr=lr,
        steps=steps_task1,
    )

    theta_i_eval = theta_i.detach().clone().requires_grad_(True)
    loss_i_after_i = loss_fn(theta_i_eval, task_i).item()

    J_i = compute_output_jacobian(output_fn, theta_i, task_i)

    theta_tmp = theta_i.detach().clone().requires_grad_(True)
    loss_j_start = loss_fn(theta_tmp, task_j)
    grad_j = torch.autograd.grad(loss_j_start, theta_tmp)[0]
    v_j = -grad_j.detach()

    I_ij = interference_score(v_j, J_i, eps=eps)

    theta_j_standard = train_task_standard(
        theta_i,
        task_j,
        loss_fn,
        lr=lr,
        steps=steps_task2,
    )

    theta_standard_eval = theta_j_standard.detach().clone().requires_grad_(True)
    loss_i_after_j_standard = loss_fn(theta_standard_eval, task_i).item()
    forgetting_standard = loss_i_after_j_standard - loss_i_after_i

    theta_j_brpl = train_task_brpl(
        theta_i,
        task_j,
        loss_fn,
        J_old=J_i,
        lr=lr,
        steps=steps_task2,
        eps=eps,
    )

    theta_brpl_eval = theta_j_brpl.detach().clone().requires_grad_(True)
    loss_i_after_j_brpl = loss_fn(theta_brpl_eval, task_i).item()
    forgetting_brpl = loss_i_after_j_brpl - loss_i_after_i

    theta_standard_taskj = theta_j_standard.detach().clone().requires_grad_(True)
    theta_brpl_taskj = theta_j_brpl.detach().clone().requires_grad_(True)

    loss_j_standard = loss_fn(theta_standard_taskj, task_j).item()
    loss_j_brpl = loss_fn(theta_brpl_taskj, task_j).item()

    return {
        "task_i": str(task_i),
        "task_j": str(task_j),
        "interference_score": I_ij,
        "loss_i_after_i": loss_i_after_i,
        "loss_i_after_j_standard": loss_i_after_j_standard,
        "loss_i_after_j_brpl": loss_i_after_j_brpl,
        "forgetting_standard": forgetting_standard,
        "forgetting_brpl": forgetting_brpl,
        "loss_j_standard": loss_j_standard,
        "loss_j_brpl": loss_j_brpl,
    }


def main():
    raise NotImplementedError(
        "Connect this script to your existing output_fn, loss_fn, theta initialisation, and task definitions."
    )


if __name__ == "__main__":
    main()
