"""Project entry point for offline request accounting. No policy is installed."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from training.deployment_feedback import population_accounting


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -B -m training.deployment",
        description="Audit recorded physical outcomes. Agent-D training and inference are unavailable.",
    )
    commands = parser.add_subparsers(dest="command")
    audit = commands.add_parser("accounting", help="check request conservation in a recorded JSON file")
    audit.add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return
    raw = args.input.read_bytes()
    result = population_accounting(json.loads(raw)["rows"])
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True
    ).strip()
    result.update(input=str(args.input), input_sha256=hashlib.sha256(raw).hexdigest(),
                  audit_commit=revision)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
