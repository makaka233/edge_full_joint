"""Reviewed JSON-compatible YAML. Select one immutable scenario per process."""
import json
import math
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
CITY_PROFILE = os.environ.get("EDGE_CITY_PROFILE")


def apply_city_profile(city, demand, profile):
    """Use one role prior across payloads. Never infer weights from measured delays."""
    if profile not in ('compact', 'dense'):
        raise ValueError("Expected a compact or dense city profile")
    cfg = city['fair']
    demand['version'] = cfg['profile']
    for kind, roles in cfg['preferred_services'].items():
        source = demand[kind]
        for role, preferred in roles.items():
            weights = [cfg['relative_activity'] if s in preferred else 1 for s in source['services']]
            source[role] = [w / sum(weights) for w in weights]
    city['profile'] = cfg['profile']
    if profile == 'dense':
        for stage, shape in cfg['dense_fp16_by_receiving_stage'].items():
            size = cfg['tensor_header_bytes'] + 2 * math.prod(shape)
            city['services']['input'][int(stage)] = size * 8 / 1_000_000


if CITY_KEY is not None:
    CITY = _load("city.yaml")
    if CITY_PROFILE is not None:
        apply_city_profile(CITY, CITY_DEMAND, CITY_PROFILE)
    rng = random.Random(int(CITY_KEY))
    nodes = [CITY["tiers"][tier] for tier in CITY["node_types"]]
    def capacities(column):
        spread = CITY["jitter"][column] if int(CITY_KEY) else 0
        return [round(row[column] * rng.uniform(1-spread, 1+spread), 6) for row in nodes]
    ENVIRONMENT = dict(ENVIRONMENT, cpu=capacities(0), ram_node=capacities(1), ssd_node=capacities(2))
    SERVICES = dict(SERVICES, **CITY["services"])
