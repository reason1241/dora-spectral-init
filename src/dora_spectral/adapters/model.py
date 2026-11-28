"""PEFT projections with only the controlled-initialization/gradient extensions."""

from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from peft.tuners._buffer_dict import BufferDict
from peft.tuners.lora.layer import Linear, LoraVariant
from torch import nn
from torch.nn import functional as F

from dora_spectral.adapters.initialization import Decomposition, decompose, initialize_factors
from dora_spectral.common.streams import (
    STREAM_VERSION,
    initialization_stream,
    reference_factor_seed,
)

CONDITIONS = {
    "A-S": ("additive", "spectral"),
    "A-R": ("additive", "random"),
    "D-S": ("detached", "spectral"),
    "D-R": ("detached", "random"),
    "E-S": ("exact", "spectral"),
    "E-R": ("exact", "random"),
    "L0": ("additive", "ordinary"),
    "D0": ("detached", "ordinary"),
}


class ControlledVariant(LoraVariant):
    """Single-adapter, zero-dropout experiment variant of PEFT's linear forward.

    PEFT still computes the base projection, casts adapter inputs and casts outputs.
    Frozen initial factors cancel the initial update without rounding a BF16 residual.
    Both frozen-factor forwards stay in the input-gradient graph.
    """

    def __init__(self, rule):
        self.rule = rule

    @torch.no_grad()
    def merge_safe(self, module, active_adapter, orig_weight):
        direction = self.direction_weight(module, active_adapter, orig_weight)
        if self.rule != "additive":
            direction = direction * self.magnitude_scale(module, active_adapter, direction)[:, None]
        return direction.to(orig_weight.dtype)

    @staticmethod
    def merge_unsafe(*args, **kwargs):
        raise NotImplementedError("use merge_and_unload(safe_merge=True) for controlled adapters")

    @staticmethod
    def unmerge(*args, **kwargs):
        raise NotImplementedError("reload the checkpoint to restore the controlled adapter")

    def direction_weight(self, module, active_adapter, base_weight):
        a = module.lora_A[active_adapter].weight
        b = module.lora_B[active_adapter].weight
        return base_weight.float() + (
            b @ a - module.lora_initial_B[active_adapter] @ module.lora_initial_A[active_adapter]
        )

    def magnitude_scale(self, module, active_adapter, direction):
        norm = direction.norm(dim=1).clamp_min(1e-12)
        if self.rule == "detached":
            norm = norm.detach()
        return module.lora_magnitude_vector[active_adapter].weight / norm

    def forward(self, module, *, active_adapter, x, result, **kwargs):
        a = module.lora_A[active_adapter]
        b = module.lora_B[active_adapter]
        delta = b(a(x)) - F.linear(
            F.linear(x, module.lora_initial_A[active_adapter]),
            module.lora_initial_B[active_adapter],
        )
        if self.rule == "additive":
            return result + delta
        direction = self.direction_weight(module, active_adapter, module.base_layer.weight)
        scale = self.magnitude_scale(module, active_adapter, direction)
        base = result if module.base_layer.bias is None else result - module.base_layer.bias
        return result + ((scale - 1) * base + scale * delta)


def make_adapter(layer, rule, rank, seed):
    """Use unmodified PEFT LoRA/DoRA classes and FP32 trainable parameters."""
    devices = [layer.weight.device.index] if layer.weight.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        adapter = Linear(
            layer,
            "default",
            r=rank,
            lora_alpha=rank,
            lora_dropout=0,
            use_dora=rule != "additive",
        )
    adapter.base_layer.requires_grad_(False)
    # Direct layer construction needs the upcast normally performed by PeftModel.
    adapter.lora_A.float()
    adapter.lora_B.float()
    if rule != "additive":
        adapter.lora_magnitude_vector.float()
        with torch.no_grad():
            adapter.lora_magnitude_vector["default"].weight.copy_(layer.weight.float().norm(dim=1))
    return adapter


def attach(
    model, condition, rank, gamma, seed, cache_dir: Path | None = None, targets=("q_proj", "v_proj")
):
    rule, initialization = CONDITIONS[condition]
    model.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0
    model.config.attention_dropout = 0.0
    layers = [
        (name, layer)
        for name, layer in model.named_modules()
        if name.rsplit(".", 1)[-1] in targets and isinstance(layer, nn.Linear)
    ]
    if not layers:
        raise ValueError("no target projections found")
    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    with torch.random.fork_rng(devices=devices):
        adapted = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=rank,
                lora_alpha=rank,
                lora_dropout=0,
                target_modules=list(targets),
                use_dora=rule != "additive",
            ),
        )
    audit = {
        "condition": condition,
        "backend": "peft",
        "stream_version": STREAM_VERSION,
        "seed_block": seed,
        "layers": [],
    }
    for name, layer in layers:
        factor_seed = reference_factor_seed(seed, name)
        adapter = make_adapter(layer, rule, rank, factor_seed)
        entry = {"name": name, "reference_factor_seed": factor_seed}
        if initialization != "ordinary":
            weight = layer.weight.detach().float()
            path = cache_dir / f"{name}.pt" if cache_dir else None
            if path and path.exists():
                values = torch.load(path, map_location=weight.device, weights_only=True)
                if values["shape"] != list(weight.shape) or values["rank"] != rank:
                    raise ValueError("SVD cache shape/rank mismatch")
                svd = Decomposition(values["u"], values["singular_values"], values["vh"])
            else:
                svd = decompose(weight, rank)
                if path:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(".tmp")
                    torch.save(
                        {
                            "shape": list(weight.shape),
                            "rank": rank,
                            "u": svd.u.cpu(),
                            "singular_values": svd.singular_values.cpu(),
                            "vh": svd.vh.cpu(),
                        },
                        temporary,
                    )
                    temporary.replace(path)
            direction_seed = initialization_stream(seed, name)
            b, a = initialize_factors(svd, initialization, gamma, direction_seed)
            entry["initialization_seed"] = direction_seed
            with torch.no_grad():
                adapter.lora_A["default"].weight.copy_(a)
                adapter.lora_B["default"].weight.copy_(b)
            # SVD/QR factors may be column-major. Preserve the actual parameter layout
            # so the cancelling forwards use identical GEMM layouts at initialization.
            adapter.lora_initial_A = BufferDict(
                {"default": adapter.lora_A["default"].weight.detach().clone()}, persistent=True
            )
            adapter.lora_initial_B = BufferDict(
                {"default": adapter.lora_B["default"].weight.detach().clone()}, persistent=True
            )
            adapter.lora_variant["default"] = ControlledVariant(rule)
            expected = (gamma * svd.singular_values).sort().values
            errors = [
                (
                    (torch.linalg.eigvalsh(gram).clamp_min(0) - expected).norm() / expected.norm()
                ).item()
                for gram in (b.T @ b, a @ a.T)
            ]
            if max(errors) > 1e-5:
                raise RuntimeError(f"factor-spectrum gate failed: {name}")
            entry["factor_spectrum_relative_errors"] = errors
        parent, _, attribute = name.rpartition(".")
        setattr(model.get_submodule(parent), attribute, adapter)
        audit["layers"].append(entry)
    audit["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return adapted, audit
