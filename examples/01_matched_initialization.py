"""Example 1: spectral vs. spectrum-matched random initialization (CPU, ~1 s).

Shows the paper's core control (README, "Background"):
  * spectral (S) factors use the top-r singular vectors of W0;
  * random (R) factors use random orthonormal directions with the SAME singular values;
  * each subtracts its own initial product, so W_res + B0 A0 == W0 in both cases.

Run:  .venv/bin/python examples/01_matched_initialization.py
"""

import torch

from dora_spectral.adapters.initialization import decompose, initialize_factors

torch.manual_seed(0)
RANK, GAMMA = 4, 1.0
weight = torch.randn(64, 48, dtype=torch.float64)  # stands in for a pretrained q/v projection
svd = decompose(weight, RANK)

print(f"W0: {tuple(weight.shape)}, rank r={RANK}, gamma={GAMMA}\n")
print(f"{'':>22}" + "".join(f"{f'sigma_{i + 1}':>10}" for i in range(RANK)))
print(f"{'top-r SVD of W0':>22}" + "".join(f"{v:10.4f}" for v in svd.singular_values))

for initialization in ("spectral", "random"):
    b, a = initialize_factors(svd, initialization, GAMMA, seed=123)
    product = b @ a
    residual = weight - product  # frozen; stays fixed during training
    b_sv = torch.linalg.svdvals(b)
    product_sv = torch.linalg.svdvals(product)[:RANK]
    print(f"{initialization + ' B0 factor':>22}" + "".join(f"{v:10.4f}" for v in b_sv))
    print(f"{initialization + ' B0 A0 product':>22}" + "".join(f"{v:10.4f}" for v in product_sv))

    # Factor singular values are sqrt(gamma * sigma); product singular values are gamma * sigma.
    assert torch.allclose(b_sv, (GAMMA * svd.singular_values).sqrt())
    assert torch.allclose(product_sv, GAMMA * svd.singular_values)
    # Starting weights are unchanged: W_res + B0 A0 == W0.
    assert torch.allclose(residual + product, weight)

b_s, _ = initialize_factors(svd, "spectral", GAMMA, seed=123)
b_r, _ = initialize_factors(svd, "random", GAMMA, seed=123)
overlap = torch.linalg.svdvals(torch.linalg.qr(b_s)[0].T @ torch.linalg.qr(b_r)[0])
print(f"\nCosines of principal angles between S and R column spaces: {overlap.numpy().round(3)}")
print("-> same spectra, same starting weights, different directions.")
print("\nOK: matched initialization checks passed.")
