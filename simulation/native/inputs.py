"""The three reviewed YAML 1.2 files use JSON-compatible syntax for stdlib-only checks."""
import json

from .paths import CONFIG


def _load(name):
    return json.loads((CONFIG / name).read_text(encoding="utf-8"))


ENVIRONMENT = _load("environment.yaml")
SERVICES = _load("services.yaml")
TRAINING = _load("training.yaml")
LONG = ENVIRONMENT["long_demand"]
LIFECYCLE = ENVIRONMENT["lifecycle"]
