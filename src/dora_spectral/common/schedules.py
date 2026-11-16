"""Optimizer-step and development-measurement schedules."""


def resolve_steps(values, horizon, epoch_steps):
    """Resolve explicit optimizer steps plus optional 'epochs' and 'final' markers."""
    if not isinstance(values, list):
        raise ValueError("measurement steps must be a list")
    steps = set()
    for value in values:
        if value == "final":
            steps.add(horizon)
        elif value == "epochs":
            steps.update(range(epoch_steps, horizon + 1, epoch_steps))
        elif type(value) is int and 0 <= value <= horizon:
            steps.add(value)
        else:
            raise ValueError(f"invalid measurement step {value!r}; horizon is {horizon}")
    return sorted(steps)
