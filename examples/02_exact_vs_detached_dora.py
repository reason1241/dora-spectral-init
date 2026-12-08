"""Example 2: exact vs. detached DoRA (CPU, a few seconds).

DoRA normalizes each output row:  w = m * z / ||z||.
  * exact DoRA (E) differentiates through ||z||;
  * detached DoRA (D, the PEFT default) treats ||z|| as a constant in backprop.
Both give identical outputs but different gradients. Part 1 reproduces the worked
example from the README; part 2 shows the same effect in the repository's PEFT adapter.

Run:  .venv/bin/python examples/02_exact_vs_detached_dora.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _tiny import tiny_model  # noqa: E402

from dora_spectral.adapters.model import attach  # noqa: E402

# Part 1: one row, z = (3, 4), m = 5, upstream gradient g = (1, 0).
print("Part 1: single row, z=(3,4), m=5, dL/dw=(1,0)")
for rule in ("exact", "detached"):
    z = torch.tensor([3.0, 4.0], requires_grad=True)
    norm = z.norm() if rule == "exact" else z.norm().detach()
    w = 5.0 * z / norm
    w.backward(torch.tensor([1.0, 0.0]))
    print(f"  {rule:>8}: w={w.detach().numpy()}  dL/dz={z.grad.numpy().round(4)}")
print("  exact gradient is perpendicular to z (radial component removed)\n")

# Part 2: the repository's adapters on a tiny Qwen2 model, same seed and initialization.
print("Part 2: tiny Qwen2 with q/v adapters, spectral initialization (D-S vs E-S)")
ids = torch.tensor([[3, 7, 11, 5, 9, 2]])
results = {}
for condition in ("D-S", "E-S"):
    model, _ = attach(tiny_model().eval(), condition, rank=4, gamma=1.0, seed=101)
    output = model(ids, labels=ids)
    output.loss.backward()
    grads = torch.cat(
        [p.grad.flatten() for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n]
    )
    results[condition] = (output.logits.detach(), output.loss.item(), grads)
    print(f"  {condition}: loss={output.loss.item():.6f}  ||grad lora_B||={grads.norm():.6f}")

(logits_d, loss_d, grad_d), (logits_e, loss_e, grad_e) = results["D-S"], results["E-S"]
assert torch.allclose(logits_d, logits_e, atol=1e-6), "forward outputs should match"
relative = ((grad_e - grad_d).norm() / grad_d.norm()).item()
assert relative > 1e-4, "gradients should differ"
print(f"  identical logits: True; relative gradient difference: {relative:.3%}")
print("\nOK: same forward pass, different gradient rule.")
