"""Construct the city directly from facilities and batch representations."""
import json
import math

from ..paths import CONFIG
from .city_infrastructure import hardware


def profile():
    hw = hardware()
    raw = json.loads((CONFIG/"city_workloads.json").read_text(encoding="utf8"))
    fields = ("work_CU", "input_Mbit", "output_Mbit", "stage_ram_GiB", "stage_ssd_GiB")
    hw.update({k: [] for k in fields})
    hw["services"] = []
    for item in raw["services"]:
        lengths = [math.prod(shape) + raw["envelope_bytes"] for shape in item["payloads"]]
        if len(lengths) != len(item["stages"]) + 1 or min(lengths) <= 0:
            raise ValueError("Each stage boundary requires one payload")
        chain = []
        for i, (_, ms, ram, ssd) in enumerate(item["stages"]):
            chain.append(len(hw["work_CU"]))
            values = (ms * raw["reference_CU_s"] / 1000, lengths[i]*8e-6,
                      lengths[i+1]*8e-6, ram, ssd)
            for k, v in zip(fields, values):
                hw[k].append(v)
        hw["services"].append(chain)
    return dict(hardware=hw, days=56, demand_keys=[20261113, 20261117])
