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


def tracking_settings(config, horizon, epoch_steps, available=500):
    tracking = config.get("tracking", {})
    if not isinstance(tracking, dict) or set(tracking) - {"accuracy", "loss"}:
        raise ValueError("tracking accepts accuracy and loss schedules")
    result = {}
    for name in ("accuracy", "loss"):
        options = tracking.get(name, {})
        if not isinstance(options, dict) or set(options) - {"steps", "examples"}:
            raise ValueError(f"tracking.{name} accepts steps and examples")
        count = options.get("examples", min(128, available) if name == "accuracy" else available)
        if type(count) is not int or not 1 <= count <= available:
            raise ValueError(f"tracking.{name}.examples must be between 1 and {available}")
        result[name] = {
            "steps": resolve_steps(options.get("steps", []), horizon, epoch_steps),
            "examples": count,
        }
    return result
