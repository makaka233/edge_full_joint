"""Offline checks for matched streams, frozen matrices and censoring."""
import unittest

from training.load_study import validate_group


def fixture():
    rows = []
    for k,n in enumerate((20,13,8)):
        s = dict(report=dict(arrived=n, completed=n, pending=0, time=7200., done=False,
                             delay=float(n), age=0.),
                 risk=dict(reason=0,pending=0,area=float(n),time=7200.),
                 packed="ab",frame="frame",counts=[n],fingerprint=10+k,
                 streams=[20,13,8,10,11,12])
        rows.append(dict(seed=1,model=12401,origin="eval-024",h=1,arm=k,
                         f=0,n=n,area=float(n),pending=0,steps=[s]))
    spec = dict(seed=1,model=12401,origin="eval-024",h=1,first=rows[0]["steps"][0])
    return spec,rows


class TestNested(unittest.TestCase):
    def test_match(self):
        validate_group(*fixture())

    def test_wrong_own_stream(self):
        spec,rows = fixture()
        rows[2]["steps"][0]["fingerprint"] += 1
        with self.assertRaises(AssertionError):
            validate_group(spec,rows)

    def test_wrong_other_stream(self):
        spec,rows = fixture()
        rows[2]["steps"][0]["streams"][4] += 1
        with self.assertRaises(AssertionError):
            validate_group(spec,rows)

    def test_changed_layout_or_resources(self):
        for key in ("packed","frame"):
            spec,rows = fixture()
            rows[1]["steps"][0][key] += "x"
            with self.assertRaises(AssertionError):
                validate_group(spec,rows)

    def test_unfinished_window_is_not_a_success(self):
        spec,rows = fixture()
        s = rows[1]["steps"][0]
        s["report"]["time"] = s["risk"]["time"] = 7000.
        with self.assertRaises(ValueError):
            validate_group(spec,rows)
