import csv
import json
from pathlib import Path

import torch

from continual.brpl import (
    compute_output_jacobian,
    interference_score,
    apply_brpl_update,
)

from networks.resistor_network import (
    make_grid_network,
    initialise_theta,
    solve_voltages,
)

from tasks.toy_tasks import make_toy_tasks


torch.set_default_dtype(torch.float64)

RESULT_DIR = Path("results/brpl")
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def train_task_standard(
    theta,
    task,
    loss_fn,
    lr=5e-2,
    steps=800,
    theta_min=-6.0,
    theta_max=6.0,
):
    theta = theta.detach().clone().requires_grad_(True)

    for _ in range(steps):
        loss = loss_fn(theta, task)
        grad = torch.autograd.grad(loss, theta)[0]

        with torch.no_grad():
            theta -= lr * grad
            theta.clamp_(theta_min, theta_max)

        theta.requires_grad_(True)

    return theta.detach()


def train_task_brpl(
    theta,
    task,
    loss_fn,
    J_old,
    lr=5e-2,
    steps=800,
    eps=1e-6,
    theta_min=-6.0,
    theta_max=6.0,
):
    theta = theta.detach().clone().requires_grad_(True)

    for _ in range(steps):
        loss = loss_fn(theta, task)
        theta = apply_brpl_update(theta, loss, J_old, lr=lr, eps=eps)

        with torch.no_grad():
            theta.clamp_(theta_min, theta_max)

        theta.requires_grad_(True)

    return theta.detach()


def train_task_regularized(
    theta_start,
    task,
    loss_fn,
    lambda_reg,
    lr=5e-2,
    steps=800,
    theta_min=-6.0,
    theta_max=6.0,
):
    """
    Train task with ordinary parameter regularisation:

        L = L_task + lambda ||theta - theta_start||^2

    This is the main baseline against BRPL.
    """

    theta_ref = theta_start.detach().clone()
    theta = theta_start.detach().clone().requires_grad_(True)

    for _ in range(steps):
        task_loss = loss_fn(theta, task)
        reg_loss = torch.mean((theta - theta_ref) ** 2)
        loss = task_loss + lambda_reg * reg_loss

        grad = torch.autograd.grad(loss, theta)[0]

        with torch.no_grad():
            theta -= lr * grad
            theta.clamp_(theta_min, theta_max)

        theta.requires_grad_(True)

    return theta.detach()


def evaluate_loss(theta, task, loss_fn):
    theta_eval = theta.detach().clone().requires_grad_(True)
    return loss_fn(theta_eval, task).item()


def run_single_pair(
    task_i,
    task_j,
    theta0,
    output_fn,
    loss_fn,
    lambda_values,
    lr=5e-2,
    steps_task1=800,
    steps_task2=800,
    eps=1e-6,
):
    results = []

    # Train first task
    theta_i = train_task_standard(
        theta0,
        task_i,
        loss_fn,
        lr=lr,
        steps=steps_task1,
    )

    loss_i_after_i = evaluate_loss(theta_i, task_i, loss_fn)

    # Old-task sensitivity
    J_i = compute_output_jacobian(output_fn, theta_i, task_i)

    # New-task gradient at theta_i
    theta_tmp = theta_i.detach().clone().requires_grad_(True)
    loss_j_start = loss_fn(theta_tmp, task_j)
    grad_j = torch.autograd.grad(loss_j_start, theta_tmp)[0]
    v_j = -grad_j.detach()

    I_ij = interference_score(v_j, J_i, eps=eps)

    # Standard task-j training
    theta_j_standard = train_task_standard(
        theta_i,
        task_j,
        loss_fn,
        lr=lr,
        steps=steps_task2,
    )

    loss_i_after_j_standard = evaluate_loss(theta_j_standard, task_i, loss_fn)
    loss_j_standard = evaluate_loss(theta_j_standard, task_j, loss_fn)

    forgetting_standard = loss_i_after_j_standard - loss_i_after_i
    abs_forgetting_standard = abs(forgetting_standard)

    # BRPL task-j training
    theta_j_brpl = train_task_brpl(
        theta_i,
        task_j,
        loss_fn,
        J_old=J_i,
        lr=lr,
        steps=steps_task2,
        eps=eps,
    )

    loss_i_after_j_brpl = evaluate_loss(theta_j_brpl, task_i, loss_fn)
    loss_j_brpl = evaluate_loss(theta_j_brpl, task_j, loss_fn)

    forgetting_brpl = loss_i_after_j_brpl - loss_i_after_i
    abs_forgetting_brpl = abs(forgetting_brpl)

    base_record = {
        "task_i": task_i.name,
        "task_j": task_j.name,
        "interference_score": I_ij,
        "loss_i_after_i": loss_i_after_i,
        "forgetting_standard": forgetting_standard,
        "abs_forgetting_standard": abs_forgetting_standard,
        "loss_j_standard": loss_j_standard,
        "forgetting_brpl": forgetting_brpl,
        "abs_forgetting_brpl": abs_forgetting_brpl,
        "loss_j_brpl": loss_j_brpl,
    }

    # Regularisation sweep
    for lambda_reg in lambda_values:
        theta_j_reg = train_task_regularized(
            theta_i,
            task_j,
            loss_fn,
            lambda_reg=lambda_reg,
            lr=lr,
            steps=steps_task2,
        )

        loss_i_after_j_reg = evaluate_loss(theta_j_reg, task_i, loss_fn)
        loss_j_reg = evaluate_loss(theta_j_reg, task_j, loss_fn)

        forgetting_reg = loss_i_after_j_reg - loss_i_after_i
        abs_forgetting_reg = abs(forgetting_reg)

        record = dict(base_record)
        record.update(
            {
                "lambda_reg": lambda_reg,
                "forgetting_reg": forgetting_reg,
                "abs_forgetting_reg": abs_forgetting_reg,
                "loss_j_reg": loss_j_reg,
            }
        )

        results.append(record)

    return results


def main():
    nx = 4
    ny = 4

    network = make_grid_network(nx=nx, ny=ny)
    tasks = make_toy_tasks(nx=nx, ny=ny)

    def output_fn(theta, task):
        V = solve_voltages(theta, network, task.fixed_voltages)
        idx = torch.tensor(task.readout_nodes, dtype=torch.long, device=theta.device)
        return V[idx]

    def loss_fn(theta, task):
        y = output_fn(theta, task)
        target = task.target.to(dtype=theta.dtype, device=theta.device)
        return torch.mean((y - target) ** 2)

    lambda_values = [
        0.0,
        1e-4,
        1e-3,
        1e-2,
        1e-1,
        1.0,
        10.0,
    ]

    all_results = []
    seeds = range(5)

    for seed in seeds:
        theta0 = initialise_theta(
            network,
            value=1.0,
            noise=0.05,
            seed=seed,
            dtype=torch.float64,
        )

        for task_i in tasks:
            for task_j in tasks:
                if task_i.name == task_j.name:
                    continue

                pair_results = run_single_pair(
                    task_i=task_i,
                    task_j=task_j,
                    theta0=theta0,
                    output_fn=output_fn,
                    loss_fn=loss_fn,
                    lambda_values=lambda_values,
                    lr=5e-2,
                    steps_task1=800,
                    steps_task2=800,
                    eps=1e-6,
                )

                all_results.extend(pair_results)

                best_reg = min(
                    pair_results,
                    key=lambda r: r["abs_forgetting_reg"],
                )

                print(
                    f"seed={seed} | {task_i.name} -> {task_j.name} | "
                    f"I={pair_results[0]['interference_score']:.4f} | "
                    f"F_std={pair_results[0]['forgetting_standard']:.6f} | "
                    f"F_brpl={pair_results[0]['forgetting_brpl']:.6f} | "
                    f"best_lambda={best_reg['lambda_reg']} | "
                    f"F_reg_best={best_reg['forgetting_reg']:.6f} | "
                    f"L_j_std={pair_results[0]['loss_j_standard']:.6f} | "
                    f"L_j_brpl={pair_results[0]['loss_j_brpl']:.6f} | "
                    f"L_j_reg_best={best_reg['loss_j_reg']:.6f}"
                )

    json_path = RESULT_DIR / "regularization_baseline_results.json"
    csv_path = RESULT_DIR / "regularization_baseline_results.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)

    print()
    print(f"Saved JSON results to: {json_path}")
    print(f"Saved CSV results to:  {csv_path}")


if __name__ == "__main__":
    main()