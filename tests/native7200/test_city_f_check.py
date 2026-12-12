import numpy as np
import pytest

from edge_joint.native7200.validation.city_f_check import inputs, ARMS, PREFIXES, layouts
from edge_joint.native7200.validation.city_value import encode
from edge_joint.native7200.validation.city_f_pairs import STATIC as STATIC_NAMES
from edge_joint.native7200.validation.environment_b_design import legal


def test_registered_cases_exact_day_holds():
    cases = inputs()
    assert len(cases) == 4
    for city, x in cases.values():
        assert set(x) == set(ARMS)
        for a, b, n in PREFIXES:
            assert np.array_equal(x[a][:n], x[b][:n])
        for a in STATIC_NAMES:
            origin = x[a[0]][int(a[1])-1 if len(a)>1 else 0]
            assert (x[a] == origin).all()
        assert all(s.flags.c_contiguous and all(legal(m,city["hardware"]) for m in s) for s in x.values())


def test_reject_altered_prefix():
    city, x = next(iter(inputs().values()))
    raw = {a:[encode(m) for m in x[a]] for a in "ABCD"}
    raw["D"][0] = raw["D"][8]
    with pytest.raises(ValueError):
        layouts(raw,city["hardware"])
