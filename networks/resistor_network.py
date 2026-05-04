from dataclasses import dataclass

import torch


@dataclass
class ResistorNetwork:
    num_nodes: int
    edges: torch.Tensor
    nx: int
    ny: int


def node_id(x, y, nx):
    return y * nx + x


def make_grid_network(nx=4, ny=4):
    """
    Create a rectangular grid resistor network.

    Nodes are indexed by:
        node_id(x, y) = y * nx + x

    Edges connect horizontal and vertical neighbours.
    """

    edges = []

    for y in range(ny):
        for x in range(nx):
            if x + 1 < nx:
                edges.append((node_id(x, y, nx), node_id(x + 1, y, nx)))
            if y + 1 < ny:
                edges.append((node_id(x, y, nx), node_id(x, y + 1, nx)))

    edges = torch.tensor(edges, dtype=torch.long)

    return ResistorNetwork(
        num_nodes=nx * ny,
        edges=edges,
        nx=nx,
        ny=ny,
    )


def initialise_theta(network, value=1.0, noise=0.05, seed=0, dtype=torch.float64):
    """
    Initialise log-conductances theta = log(g).
    """

    generator = torch.Generator()
    generator.manual_seed(seed)

    num_edges = network.edges.shape[0]
    g0 = value * torch.ones(num_edges, dtype=dtype)

    if noise > 0:
        g0 = g0 * torch.exp(noise * torch.randn(num_edges, generator=generator, dtype=dtype))

    theta0 = torch.log(g0)

    return theta0


def build_laplacian(theta, network):
    """
    Build weighted graph Laplacian L(theta).

    Conductances are g = exp(theta), so they remain positive.
    """

    g = torch.exp(theta)

    edges = network.edges.to(theta.device)
    num_edges = edges.shape[0]
    num_nodes = network.num_nodes

    B = torch.zeros(
        (num_edges, num_nodes),
        dtype=theta.dtype,
        device=theta.device,
    )

    row = torch.arange(num_edges, device=theta.device)
    i = edges[:, 0]
    j = edges[:, 1]

    B[row, i] = 1.0
    B[row, j] = -1.0

    L = B.T @ torch.diag(g) @ B

    return L


def solve_voltages(theta, network, fixed_voltages, ridge=1e-10):
    """
    Solve Kirchhoff equations with fixed Dirichlet boundary voltages.

    fixed_voltages should be a dictionary:
        {node_index: voltage_value}
    """

    L = build_laplacian(theta, network)
    n = network.num_nodes

    fixed_idx = torch.tensor(
        list(fixed_voltages.keys()),
        dtype=torch.long,
        device=theta.device,
    )

    fixed_vals = torch.tensor(
        list(fixed_voltages.values()),
        dtype=theta.dtype,
        device=theta.device,
    )

    all_idx = torch.arange(n, device=theta.device)
    free_mask = torch.ones(n, dtype=torch.bool, device=theta.device)
    free_mask[fixed_idx] = False
    free_idx = all_idx[free_mask]

    L_ff = L[free_idx][:, free_idx]
    L_fb = L[free_idx][:, fixed_idx]

    rhs = -L_fb @ fixed_vals

    eye = torch.eye(
        L_ff.shape[0],
        dtype=theta.dtype,
        device=theta.device,
    )

    V_free = torch.linalg.solve(L_ff + ridge * eye, rhs)

    V = torch.zeros(n, dtype=theta.dtype, device=theta.device)
    V[fixed_idx] = fixed_vals
    V[free_idx] = V_free

    return V
