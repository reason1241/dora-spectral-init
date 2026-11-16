"""Condition names shared by experiments and paired comparisons."""

DEFAULT_CONDITIONS = ("A-S", "A-R", "D-S", "D-R", "E-S", "E-R", "L0", "D0")


def condition_settings(config):
    values = config.get("conditions", list(DEFAULT_CONDITIONS))
    if (
        not isinstance(values, list)
        or not values
        or any(not isinstance(value, str) or value not in DEFAULT_CONDITIONS for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("conditions must be a nonempty list of distinct supported condition names")
    return list(values)


