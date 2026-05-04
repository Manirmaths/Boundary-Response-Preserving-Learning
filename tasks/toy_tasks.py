from dataclasses import dataclass

import torch

from networks.resistor_network import node_id


@dataclass
class VoltageTask:
    name: str
    fixed_voltages: dict
    readout_nodes: list
    target: torch.Tensor


def make_toy_tasks(nx=4, ny=4, dtype=torch.float64):
    """
    Create small voltage-response tasks for testing sequential learning.

    Each task clamps two boundary nodes and asks the network to match target
    voltages at selected readout nodes.
    """

    c1 = node_id(1, 1, nx)
    c2 = node_id(2, 1, nx)
    c3 = node_id(1, 2, nx)
    c4 = node_id(2, 2, nx)

    tasks = []

    tasks.append(
        VoltageTask(
            name="A_left_to_right",
            fixed_voltages={
                node_id(0, 1, nx): 1.0,
                node_id(nx - 1, 1, nx): 0.0,
            },
            readout_nodes=[c1, c2, c3, c4],
            target=torch.tensor([0.80, 0.25, 0.70, 0.30], dtype=dtype),
        )
    )

    tasks.append(
        VoltageTask(
            name="B_bottom_to_top",
            fixed_voltages={
                node_id(1, 0, nx): 1.0,
                node_id(1, ny - 1, nx): 0.0,
            },
            readout_nodes=[c1, c2, c3, c4],
            target=torch.tensor([0.75, 0.65, 0.25, 0.35], dtype=dtype),
        )
    )

    tasks.append(
        VoltageTask(
            name="C_diagonal_main",
            fixed_voltages={
                node_id(0, 0, nx): 1.0,
                node_id(nx - 1, ny - 1, nx): 0.0,
            },
            readout_nodes=[c1, c2, c3, c4],
            target=torch.tensor([0.85, 0.55, 0.45, 0.15], dtype=dtype),
        )
    )

    tasks.append(
        VoltageTask(
            name="D_diagonal_opposite",
            fixed_voltages={
                node_id(nx - 1, 0, nx): 1.0,
                node_id(0, ny - 1, nx): 0.0,
            },
            readout_nodes=[c1, c2, c3, c4],
            target=torch.tensor([0.35, 0.80, 0.20, 0.65], dtype=dtype),
        )
    )

    tasks.append(
        VoltageTask(
            name="A_left_to_right_conflict",
            fixed_voltages={
                node_id(0, 1, nx): 1.0,
                node_id(nx - 1, 1, nx): 0.0,
            },
            readout_nodes=[c1, c2, c3, c4],
            target=torch.tensor([0.20, 0.75, 0.30, 0.70], dtype=dtype),
        )
    )

    tasks.append(
        VoltageTask(
            name="B_bottom_to_top_conflict",
            fixed_voltages={
                node_id(1, 0, nx): 1.0,
                node_id(1, ny - 1, nx): 0.0,
            },
            readout_nodes=[c1, c2, c3, c4],
            target=torch.tensor([0.25, 0.35, 0.75, 0.65], dtype=dtype),
        )
    )
    return tasks
