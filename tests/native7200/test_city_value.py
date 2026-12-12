"""Check selector, timing search, no-queue physics and paired input accounting."""
from itertools import product
from hashlib import sha256
import json

import numpy as np

from edge_joint.native7200.validation.city_value import CONTROLS, lock, offline, tape, profile, idle_max
from edge_joint.native7200.validation.city_verify import _check_input
from edge_joint.native7200.validation.environment_b_build import routes
from edge_joint.native7200.validation.environment_b_design import fees
from scripts.native_7200s import command_for


def test_lock():
    same = dict.fromkeys(CONTROLS, -10.)
    alternate = dict(same, whole5=-3.,split5=-4.)
    assert lock([same,alternate])["selected"] == "whole5"
    assert lock([same,alternate])["replica"] == "5"
    assert lock([same,same])["replica"] == "4"


def test_search_uses_switch_fee():
    hw=profile()["hardware"]
    x,y=np.eye(28,32,dtype=bool), np.roll(np.eye(28,32,dtype=bool),2,axis=1)
    controls={"a":x,"b":y}
    pay=np.array([[0.,-1.],[-.00001,0.],[0.,-1.],[-1.,0.]])
    def reward(route):
        value=sum(row[int(k=="b")] for row,k in zip(pay,route))
        return value-sum(fees(controls[v],controls[u],hw)[1] for u,v in zip(route,route[1:]))
    route=offline(hw, controls, pay)
    assert route==["a","a","a","b"]
    assert reward(route)==max(reward(r) for r in product(controls, repeat=len(pay)))


def test_payload_and_clock(tmp_path):
    spec=profile()
    hw=spec["hardware"]
    assert len(hw["work_CU"])==28 and hw["input_Mbit"][1]==(4*320*320*3+32)*8e-6
    for s in hw["services"]:
        for k in s[1:]:
            assert hw["input_Mbit"][k]==hw["output_Mbit"][k-1]
    delay=routes(hw)[2]
    x=np.ones((28,32),bool)
    idle=idle_max(hw,delay,x)
    assert idle.shape==(32,10) and idle.max()<1.5
    batch,offsets,rates,stamp=tape(spec,7,20261113,2,tmp_path)
    assert sha256(batch).hexdigest()==stamp
    assert len(_check_input(batch,json.loads((tmp_path/"input.json").read_text())))==3
    assert np.all(rates[0]==np.array(hw["work_CU"])*2)
    counts=np.bincount(batch["service"][:offsets[1]],minlength=10)
    assert rates[1,0]==counts[0]/7200*hw["work_CU"][0]


def test_entry():
    command, _, dest=command_for("env-c",["--output","runs/results/NATIVE7200_ENV_C_20261212/temp","--preflight-only"])
    assert dest.name=="temp" and "edge_joint.native7200.validation.city_value" in command
