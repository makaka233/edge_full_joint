#!/usr/bin/env python3
"""Extract a small independently reproducible P9/V1 reference fixture.

Give the FULL original GitHub Actions artifact ZIP (not any reconstructed
request generator) as --archive. Output is a source-owned raw-request prefix
and a verified artifact/fixture manifest. Never manufacture any finish time.
"""
from pathlib import Path
import argparse,gzip,hashlib,io,json,zipfile
EXPECTED='adc1a73cd11d35dec7e6e2b5078d1f7e9aee6b6b085d6f72de7dcc384835d7e9'

def sha(data):return hashlib.sha256(data).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--first-seconds',type=float,default=102.)
    a=p.parse_args()
    assert a.first_seconds>101.5
    content=a.archive.read_bytes(); assert sha(content)==EXPECTED, 'NOT the actual original GitHub Actions physical-run archive'
    rows=[];manifest={'archive_sha256':EXPECTED,'source_run':48554894538,'source_commit':'16b6e944fc6ce8b528b56a1249d41adc95ff5d0c',
                      'fixture_cutoff_seconds':a.first_seconds,'arms':{}}
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        assert z.read('commit.txt').decode().strip()==manifest['source_commit']
        for arm in ('A','B'):
            name=f'normal20/{arm}/raw_requests/period-0000.jsonl.gz'
            with gzip.GzipFile(fileobj=io.BytesIO(z.read(name))) as f:
                source=[json.loads(x) for x in f]
            keep=[r for r in source if r['arrival']<a.first_seconds]
            assert max(r['arrival'] for r in keep)>101.5
            assert sorted(r['id'] for r in keep)==list(range(max(r['id'] for r in keep)+1))
            sub=a.out/'normal20'/arm/'raw_requests';sub.mkdir(parents=True,exist_ok=True)
            out=sub/'period-0000.jsonl.gz'
            # deterministic gzip: no timestamps or host filename in fixture
            with out.open('wb') as fd:
                with gzip.GzipFile(fileobj=fd,mode='wb',mtime=0,filename='') as gz:
                    for r in keep:gz.write((json.dumps(r,separators=(',',':'),sort_keys=True)+'\n').encode())
            manifest['arms'][arm]={'count':len(keep),'file_sha256':sha(out.read_bytes()),
                                   'first_id':0,'last_id':max(r['id'] for r in keep)}
    (a.out/'source_identity.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
