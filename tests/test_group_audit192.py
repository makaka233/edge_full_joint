"""Synthetic checks only. No saved policies, training, World or evaluation subprocess."""
import unittest
from unittest.mock import patch

from research.REBUILD192 import group_audit as audit, group_panels as queue


class GroupAudit(unittest.TestCase):
    def test_dispatch_scope_and_peer_slots(self):
        anchor = (b'    if entry and entry[0] == "study192":\r\n'
                  b'        if entry[1:2] == ["groupmass"]:\r\n'
                  b'            from training.groupmass192 import main as groupmass192\r\n'
                  b'            return groupmass192(entry[2:])\r\n'
                  b'        from training.run192 import main as study192\r\n'
                  b'        return study192(entry[1:])\r\n')
        branch = anchor[anchor.index(b'        if entry[1:2]'):anchor.index(b'        from training.run192')]
        extra = branch.replace(b"groupmass", b"example")
        head = anchor.replace(branch, extra+branch)
        local = head.replace(b"\r\n", b"\n")+b"    return launch191(entry)\n"
        self.assertTrue(queue.dispatch_matches(anchor, head, local))
        self.assertFalse(queue.dispatch_matches(anchor, anchor, local))
        for wrong in (head.replace(extra, extra+extra), head.replace(b"entry[2:]", b"entry[3:]"),
                      head.replace(b"study192", b"other")):
            self.assertFalse(queue.dispatch_matches(anchor, wrong, wrong))
        self.assertEqual(queue.QUEUES, tuple("queue_"+c for c in "abcdef"))
        with patch.object(queue, "source_ready", return_value=True), patch.object(
                queue, "occupied", side_effect=lambda q: q in ("queue_b", "queue_e")):
            self.assertFalse(queue.available())

    def test_grid(self):
        jobs = list(queue.plan())
        self.assertEqual(len(jobs), 36)
        self.assertEqual(sum(len(j["at"]) for j in jobs), 44)
        self.assertEqual(len(list(audit.jobs(48))), 6)
        self.assertEqual(len(list(audit.jobs(1536))), 72)
        self.assertEqual(queue.TRAIN, ("study192 groupmass learn --run h9_group --seed 192941 "
                                      "--steps 12 --pairs 2 --updates 1536 --workers 4").split())
        for job in jobs:
            cmd = job["cmd"][4:]
            self.assertEqual(cmd[:7], ["study192", "groupmass", "validate", "--run", job["name"],
                                      "--source", "h9_group"])
            self.assertEqual(list(map(int, cmd[cmd.index("--at")+1:])), job["at"])
        self.assertEqual([j["at"] for j in jobs if j["first"] == 36], [[48], [512], [1000], [1536]])
        self.assertEqual([j["at"] for j in jobs if j["first"] == 24 and j["update"] in (48, 1000)],
                         [[0, 8, 24, 48], [992, 1000]])

    def test_anchored_dispatch_and_files(self):
        lock = dict(files={"groupmass192.py": "a", "category192.py": "b"},
                    commands=["groupmass", "category"])
        proof = dict(added_commands=["more", "groupmass", "category"])
        audit.check_version(proof, lock["files"], lock)
        with self.assertRaises(ValueError):
            audit.check_version(proof, {"groupmass192.py": "a", "category192.py": "bad"}, lock)
        with self.assertRaises(ValueError):
            audit.check_version(dict(added_commands=["category", "groupmass"]), lock["files"], lock)

    def test_initial_and_forecast_drift(self):
        row = {"actor": 0, "forecast": 0, "optimizer": 0, "response.table": 0}
        self.assertEqual(audit.compare_fields(row, row, 0), [])
        for u, k in [(0, "actor"), (1, "response.table"), (2, "forecast"), (1536, "optimizer")]:
            with self.assertRaises(ValueError):
                audit.compare_fields(row, {**row, k: 1}, u)
        self.assertEqual(audit.compare_fields(row, {**row, "actor": 1}, 1), ["actor"])
        self.assertEqual(audit.compare_fields(row, {**row, "response.table": 1}, 2), ["response.table"])
        sig = dict(ledger_sha256="a", arrays_sha256="b", spread=1., replay=0., logp=audit.np.array([-.2]))
        result = audit.base.first_match(sig, dict(sig, logp=sig["logp"]+1.e-10))
        self.assertLess(result["max_logp_abs"], 1.e-7)
        with self.assertRaises(AssertionError):
            audit.base.first_match(sig, dict(sig, logp=sig["logp"]+2.e-7))
        with self.assertRaises(ValueError):
            audit.base.first_match(sig, dict(sig, arrays_sha256="c"))

    def test_h8_repeat_guard(self):
        job = next(j for j in audit.jobs(48) if j["name"] == audit.repeat_check.ORIGINAL)
        doc = dict(path=audit.Path(job["name"]), provenance=dict(version=dict(added_files={})))
        with patch.object(audit, "jobs", return_value=[job]), patch.object(audit.Path, "is_file",
                return_value=True), patch.object(audit.repeat_check, "registered_directory",
                return_value=doc), patch.object(audit.base, "check_version"):
            args = ({audit.history.H6: {"hashes": {}}}, {}, {audit.H8: {}}, 48)
            with self.assertRaisesRegex(ValueError, "repeat proof"):
                audit.inventory(*args)
            doc["path"] = audit.Path(audit.repeat_check.REPEAT)
            doc["provenance"]["repeated"] = {}
            complete, inv = audit.inventory(*args)
            self.assertEqual(complete, {})
            self.assertEqual(inv["unpaired"], [dict(first=36, checkpoint=48, missing=[audit.H9])])

    def test_role_direction_and_incomplete(self):
        original = {audit.H8: "old", audit.H9: "new"}
        self.assertEqual(audit.restore({"methods": audit.slots(original)})["methods"], original)
        x = dict(cold_severe=False, severe=True, stable=False, drain_s=1200.)
        y = dict(cold_severe=False, severe=False, stable=True, drain_s=200.)
        risks = audit.risks([x, y], [y, y], 1000)
        self.assertEqual([risks["severe"][m] for m in ("h8", "h9", "new", "removed")], [1, 0, 0, 1])
        old = dict(weighted_s=1., median_s=1., severe=0, expiring_after_900=0, stable=True)
        new = dict(old, weighted_s=.8, median_s=.8)
        good = dict(h8=old, h9=new, all=dict(weighted=dict(paired_95=[-.3, -.1]), improved=7, systems=8))
        stats = {f"{u}_{k}": good for k, (_, _, grid) in audit.duration.PANELS.items() for u in grid}
        reports = {m: dict(status="supported_on_registered_grid_only") for m in audit.METHODS}
        inventory = dict(pending=[], unpaired=[])
        self.assertTrue(audit.result(reports, stats, inventory)["development_benefit"])
        self.assertFalse(audit.endpoint(dict(good, h8=new, h9=old))["benefit"])
        del stats["48_36"]
        result = audit.result(reports, stats, inventory)
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["development_benefit"])


if __name__ == "__main__":
    unittest.main()
