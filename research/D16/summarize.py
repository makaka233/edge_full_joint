"""Summarize existing D16 evidence; never run simulation or optimization."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/results/D16'


def main():
    result = json.loads((OUT / 'check01/results.json').read_bytes())
    for action in result['actions']:
        path = OUT / 'check01' / f"action-{action['seed']}-{action['period']}.npz"
        assert sha256(path.read_bytes()).hexdigest() == action['artifact_sha256']
    counts = [r['count_by_stage'] for r in result['actions']]
    suite = ET.parse(OUT / 'regression03/junit.xml').getroot().find('testsuite')
    assert suite is not None and suite.attrib['failures'] == '0' and suite.attrib['errors'] == '0'
    evidence = sorted(p for p in OUT.rglob('*') if p.is_file() and
                      ('check01' in p.parts or p.suffix in ('.log', '.xml')))
    report = dict(
        report_source_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        mechanism_source_sha=result['sha'],
        final_test_source_sha='9d8a372b5340e38abb4c69976fb3fbca94b8a44a',
        formal_policy_training=False, learned_policy_physical_transitions=0,
        actions=len(counts),
        mean_copies_first_seven=sum(sum(x[:7]) for x in counts)/(7*len(counts)),
        mean_copies_last_seven=sum(sum(x[-7:]) for x in counts)/(7*len(counts)),
        copies_fraction_first_half=sum(sum(x[:14]) for x in counts)/sum(map(sum, counts)),
        note='Six construction samples; stage heterogeneity and initialization confound causal attribution.',
        final_regression={k:suite.attrib[k] for k in ('tests','failures','errors','skipped','time')},
        artifacts={p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,
                   sha256=sha256(p.read_bytes()).hexdigest()) for p in evidence})
    (OUT / 'evidence.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='artifacts'}, indent=2))


if __name__ == '__main__':
    main()
