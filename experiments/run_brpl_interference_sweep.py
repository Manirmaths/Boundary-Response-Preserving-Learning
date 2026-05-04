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


def run_single_pair(
    task_i,
    task_j,
    theta0,
    output_fn,
    loss_fn,
    lr=5e-2,
    steps_task1=800,
    steps_task2=800,
    eps=1e-6,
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
        "task_i": task_i.name,
        "task_j": task_j.name,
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

    results = []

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

                result = run_single_pair(
                    task_i=task_i,
                    task_j=task_j,
                    theta0=theta0,
                    output_fn=output_fn,
                    loss_fn=loss_fn,
                    lr=5e-2,
                    steps_task1=800,
                    steps_task2=800,
                    eps=1e-6,
                )

                result["seed"] = seed
                results.append(result)

                print(
                    f"seed={seed} | {task_i.name} -> {task_j.name} | "
                    f"I={result['interference_score']:.4f} | "
                    f"F_std={result['forgetting_standard']:.6f} | "
                    f"F_brpl={result['forgetting_brpl']:.6f} | "
                    f"L_j_std={result['loss_j_standard']:.6f} | "
                    f"L_j_brpl={result['loss_j_brpl']:.6f}"
                )

    json_path = RESULT_DIR / "brpl_interference_results.json"
    csv_path = RESULT_DIR / "brpl_interference_results.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print()
    print(f"Saved JSON results to: {json_path}")
    print(f"Saved CSV results to:  {csv_path}")


if __name__ == "__main__":
    main()
