"""Reviewed JSON-compatible YAML. Select one immutable scenario per process."""
import json
import os
import random

from .paths import CONFIG


def _load(name):
    return json.loads((CONFIG / name).read_text(encoding="utf-8"))


ENVIRONMENT = _load("environment.yaml")
SERVICES = _load("services.yaml")
TRAINING = _load("training.yaml")
LONG = ENVIRONMENT["long_demand"]
LIFECYCLE = ENVIRONMENT["lifecycle"]
CITY_DEMAND = _load("city_demand.yaml")
CITY = None
CITY_KEY = os.environ.get("EDGE_CITY_RESOURCE")
if CITY_KEY is not None:
    CITY = _load("city.yaml")
    rng = random.Random(int(CITY_KEY))
    nodes = [CITY["tiers"][tier] for tier in CITY["node_types"]]
    def capacities(column):
        spread = CITY["jitter"][column] if int(CITY_KEY) else 0
        return [round(row[column] * rng.uniform(1-spread, 1+spread), 6) for row in nodes]
    ENVIRONMENT = dict(ENVIRONMENT, cpu=capacities(0), ram_node=capacities(1), ssd_node=capacities(2))
    SERVICES = dict(SERVICES, **CITY["services"])
