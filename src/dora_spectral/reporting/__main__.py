"""Generate a report from saved experiment evidence."""

import argparse
from pathlib import Path

from dora_spectral.common.io import read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="experiment root, or one rank directory")
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.resamples < 100:
        parser.error("use at least 100 bootstrap resamples")
    settings = read_json(args.directory / "settings.json")
    from dora_spectral.reporting.report import analyze

    analyze(args.directory, settings, args.resamples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
