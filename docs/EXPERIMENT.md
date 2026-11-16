# Implementation

The Python experiments define the scientific settings and stage order:

- [Fixed-setting GSM8K rank comparison](../experiments/README.md).
- [Tuned MetaMathQA → GSM8K comparison](../experiments/METAMATHQA.md).

Use [setup](SETUP.md) for installation, the [run guide](RUN_STUDY.md) for commands,
and [outputs](OUTPUTS.md) for shared reports and checkpoint archives. Earlier
execution code and protocols are available through the
[historical reference](HISTORICAL_RESULTS.md#retired-execution-modules).

## Conditions

| Condition | Adaptation rule | Initialization |
| --- | --- | --- |
| A-S / A-R | Additive | Spectral / spectrum-matched random |
| D-S / D-R | DoRA, detached denominator | Spectral / spectrum-matched random |
| E-S / E-R | DoRA, attached denominator (exact gradient) | Spectral / spectrum-matched random |
| L0 | Ordinary PEFT LoRA | Random A, zero B |
| D0 | Ordinary PEFT detached DoRA | Random A, zero B |

At identical parameters, the controlled attached and detached DoRA variants compute
the same forward outputs. Attached DoRA additionally propagates gradients through
the direction's row norm. Both variants use the same frozen initial correction.

## Arithmetic and model construction

Both experiments pin Qwen2.5-1.5B base and target query/value projections. Rank,
training data, LR selection, confirmation seeds, and measurements are defined in
each experiment. Their shared defaults include three epochs, effective batch 32,
microbatch 4, and greedy generation with at most 512 new tokens.

Base computation uses BF16. Adapter parameters, magnitudes, norms, and optimizer
state use FP32. Adapter alpha equals rank (multiplier 1), dropout is zero, and
training and evaluation both use unmerged adapters. Training requires a GPU with
native BF16 support; validate memory and numerical behavior on the intended GPU
before producing results.

Controlled initialization preserves the pretrained direction through
`W0 + (BA - B0A0)`. Frozen factors A0/B0 store the initial correction; their forward
remains differentiable with respect to inputs. DoRA magnitudes start at the FP32
row norms of W0. Base projections retain native BF16 arithmetic, while adapter
branches and norm calculations use FP32.

Controlled checkpoints contain frozen corrections as well as trainable adapters.
Load them using the repository's checkpoint utilities and pinned base model.
Standard PEFT export/merge does not reconstruct the controlled correction.

## Source responsibilities

- [model.py](../src/dora_spectral/adapters/model.py) constructs PEFT adapters and
  implements the controlled forwards. L0/D0 use stock LoRA/DoRA forwards.
- [initialization.py](../src/dora_spectral/adapters/initialization.py) computes exact
  SVD (`gesvd` on CUDA), balanced spectral factors, and spectrum-matched random
  factors. SVD caches are shared by model revision and rank.
- [datasets.py](../src/dora_spectral/tasks/datasets.py) composes independent training
  and evaluation data specifications. Task helpers prepare splits, format answers,
  and score generated responses. [data.py](../src/dora_spectral/engine/data.py)
  handles generic padding/batching; training supervises answer tokens and EOS.
- [training.py](../src/dora_spectral/engine/training.py) owns token-normalized
  accumulation, the full-horizon LR schedule, checkpointing, and measurement
  boundaries. [evaluation.py](../src/dora_spectral/evaluation.py) computes
  answer-token loss and generates responses while preserving training state.
- [runs.py](../src/dora_spectral/workflows/runs.py) trains or evaluates supplied
  models and rows. Experiment functions load components and attach adapters.
- [tracking.py](../src/dora_spectral/engine/tracking.py),
  [gsm8k_evaluation.py](../src/dora_spectral/workflows/gsm8k_evaluation.py), and
  [math_metrics.py](../src/dora_spectral/workflows/math_metrics.py) implement the
  experiments' development measurements.
- [validation.py](../src/dora_spectral/workflows/validation.py) implements the
  real-model numerical, learning, memory, and resume gates. Python experiments
  provide settings/prepared data directly. Its standalone CLI still accepts YAML.
- [diagnostics.py](../src/dora_spectral/engine/diagnostics.py) measures effective
  weights and implements reversible exact/detached AdamW counterfactual probes.
- [reporting](../src/dora_spectral/reporting/) reads saved evidence and generates
  tables and plots. Historical studies use the independent
  [analysis command](HISTORICAL_RESULTS.md#offline-analysis).
- [tests/reference.py](../tests/reference.py) provides the dense mathematical
  reference used by tests and the initialization notebook.

See the [source map](../src/dora_spectral/README.md) for the complete module list.

## Determinism and resume

[streams.py](../src/dora_spectral/common/streams.py) derives stable 64-bit seeds
from the stream version, seed block, purpose, and target-matrix name. Controlled
random directions use `init`; ordinary reference factors use `ref-factor`;
shuffling uses `data-order`. Conditions, LR, and gamma are excluded so paired runs
share the intended draws. Projection initialization is independent of registration
order. Data ordering advances continuously across epochs and is reconstructed on
resume.

`run.json` records the stream version and data-order seed; `initialization.json`
records per-projection seeds. Checkpoints commit completed updates before optional
measurements and diagnostic probes. Interrupted measurements are retried from that
state. Promoted tuning candidates continue the same optimizer and full-horizon LR
schedule; confirmation runs start independently on their fresh paired seeds.
