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
REGIONAL_PROFILES = ('regional', 'regional_multiday')


def apply_city_profile(city, demand, profile):
    """Use one role prior across payloads. Never infer weights from measured delays."""
    if profile not in ('compact', 'dense', *REGIONAL_PROFILES):
        raise ValueError("Unknown city profile")
    cfg = city['fair']
    element_bytes = 2
    if profile in REGIONAL_PROFILES:
        regional = _load('city_regional.yaml')
        cfg = dict(cfg, profile=regional['profile'], preferred_services=regional['preferred_services'])
        city.update(tiers=regional['tiers'], node_types=regional['region_nodes'] * 4)
        city['service_mbps'] = regional['service_mbps']
        element_bytes = regional['tensor_bytes_per_element']
        demand['fixed_fraction'] = regional['fixed_fraction']
        for field in ('out_probability','depart_hours','return_hours'):
            demand['mobile'][field] = regional[field]
        if profile == 'regional_multiday':
            demand['multiday'] = dict(regional['multiday'], base_version=regional['profile'])
            cfg['profile'] = demand['multiday']['version']
    demand['version'] = cfg['profile']
    for kind, roles in cfg['preferred_services'].items():
        source = demand[kind]
        for role, preferred in roles.items():
            weights = [cfg['relative_activity'] if s in preferred else 1 for s in source['services']]
            source[role] = [w / sum(weights) for w in weights]
    city['profile'] = cfg['profile']
    if profile in ('dense', *REGIONAL_PROFILES):
        for stage, shape in cfg['dense_fp16_by_receiving_stage'].items():
            size = cfg['tensor_header_bytes'] + element_bytes * math.prod(shape)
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
    if CITY_PROFILE in REGIONAL_PROFILES:
        rate = CITY['service_mbps']
        ENVIRONMENT['directed_bandwidth_mbps'] = [
            rate['local' if a//8 == b//8 else 'interregion']
            for a,b,_ in ENVIRONMENT['edges'] for _direction in range(2)]
    SERVICES = dict(SERVICES, **CITY["services"])
