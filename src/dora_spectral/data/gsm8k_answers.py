"""Parse and compare GSM8K numeric answers."""

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction


def parse_answer(text: str) -> Fraction | None:
    if "####" not in text:
        return None
    value = text.rsplit("####", 1)[1].strip()
    match = re.fullmatch(
        r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/[+-]?\d+)?)\s*[.!]?", value
    )
    if not match:
        return None
    try:
        value = match[1].replace(",", "")
        if "/" in value:
            numerator, denominator = value.split("/")
            return Fraction(Decimal(numerator)) / Fraction(Decimal(denominator))
        return Fraction(Decimal(value))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def score_answer(text: str, reference: str, truncated: bool = False) -> bool:
    predicted, expected = parse_answer(text), parse_answer(reference)
    return (
        not truncated and predicted is not None and expected is not None and predicted == expected
    )
