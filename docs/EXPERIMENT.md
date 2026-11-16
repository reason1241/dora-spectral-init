# How one experiment runs

The recipe is the entry point. `experiments/metamathqa.py` prepares declared data,
constructs a PEFT model for one condition, supplies a saved development-measurement plan
to the training callback, and calls `training.train`. That function constructs stock
Hugging Face Trainer. Trainer owns loss, batches, accumulation, optimization, scheduling
and checkpoint resume. The callback measures saved optimizer states and requests stops.

`tuning.py` screens LRs, continues the top two from their saved optimizer states and
freezes a per-condition choice. Confirmation constructs fresh seeded models. Test code
requires each non-BASE run's completed matching checkpoint before accessing official
examples. It reconstructs the pinned base/custom adapter and loads compact PEFT weights.
BASE is an explicit separate condition.

`measurements` computes global answer-token NLL and greedy GSM8K accuracy under saved
example IDs. Evaluation restores model mode, cache policy, tokenizer padding and RNG
state even when interrupted. A completed metrics record commits a measurement; missing
work at the saved step is retried before another update.

`reporting` reads the same plans and prediction records to produce paired comparisons.
It runs without training libraries, caches or weights. Exports preserve each run's
producer context and reject conflicting outcomes. No custom archive or service is needed.

See the [source map](../src/dora_spectral/README.md),
[current protocol](../experiments/METAMATHQA.md), and [artifacts](OUTPUTS.md).
