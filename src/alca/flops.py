"""Analytic per-sample FLOP counts (PLAN.md M4 formulas). M3 uses only these basic terms;
M4 extends this file and validates it against torch.utils.flop_counter.FlopCounterMode.
`dims` = [d_0, d_1, ..., d_L] (input, hidden..., output); layer j maps d_{j-1} -> d_j."""


def linear(d_in: int, d_out: int) -> int:
    """Forward, input-gradient, or weight-gradient of one linear layer: 2·d_in·d_out."""
    return 2 * d_in * d_out


def weight_grad(dims, l: int) -> int:
    return linear(dims[l - 1], dims[l])


def downstream_backward(dims, l: int) -> int:
    """Input-gradient chain from the output down to h_l: Σ_{j=l+1}^{L} 2·d_{j-1}·d_j (§7 #8)."""
    return sum(linear(dims[j - 1], dims[j]) for j in range(l + 1, len(dims)))


def forward(dims) -> int:
    return sum(linear(dims[j - 1], dims[j]) for j in range(1, len(dims)))
