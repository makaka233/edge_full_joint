"""Release-gate attestation must re-read physical event tapes, not trust a JSON receipt.

The reference tapes must be independently exported by the original P9 code. The
attestation requires actual on-disk tapes, verifies their SHA-256 and re-runs the
ordered strict comparison. It does not create evidence or assert provenance for
files that cannot be verified independently.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
try:
    from scripts.compare_p9_tapes import compare, SOURCE_P9_COMMIT
except ModuleNotFoundError:
    from compare_p9_tapes import compare, SOURCE_P9_COMMIT


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


SOURCE_BLOBS={'physics.py':'dbf455dbcc6b26436a7c45184ff505f62be18f4a',
              'cancellable.py':'9a229b5bbe6fd19ae2593b4da63050e99e1f93cf'}

def git_blob_sha(path):
    body=Path(path).read_bytes()
    return hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()

def verify(case, receipt_path, *, minimum_records=1000, require_source_provenance=True):
    path=Path(receipt_path).resolve()
    receipt=json.loads(path.read_text(encoding='utf8'))
    if receipt.get('status')!='PASS' or receipt.get('source_commit')!=SOURCE_P9_COMMIT:
        raise ValueError('P9 source identity or status mismatch')
    if receipt.get('case')!=case:
        raise ValueError('Mismatched P9 scenario name')
    names=('source_trace_path','candidate_trace_path')
    if any(not isinstance(receipt.get(name),str) or not receipt[name].strip() for name in names):
        raise ValueError('Both physical tape paths must be present')
    # Absolute paths are allowed to support independent reference repositories.
    # Relative paths are relative to the receipt, never the caller's working dir.
    def resolved(name):
        p=Path(receipt[name])
        return (p if p.is_absolute() else path.parent/p).resolve(strict=True)
    src,dst=(resolved(name) for name in names)
    if src==dst:
        raise ValueError('Reference and candidate traces must be independent files')
    if require_source_provenance:
        provenance_file=Path(str(src)+'.provenance.json')
        provenance=json.loads(provenance_file.read_text())
        if (provenance.get('source_commit')!=SOURCE_P9_COMMIT or
                provenance.get('source_class')!='CancellablePeriodSimulator' or
                provenance.get('source_trace_sha256')!=digest(src)):
            raise ValueError('Original source trace provenance is invalid')
        for name,expected in SOURCE_BLOBS.items():
            entry=provenance['source_files'][name]
            source_file=Path(entry['path'])
            if not source_file.is_absolute():
                source_file=provenance_file.parent/source_file
            if entry['git_blob_sha']!=expected or git_blob_sha(source_file)!=expected:
                raise ValueError(f'Original Python source {name} does not match frozen Git blob')
    if src.stat().st_size<=0 or dst.stat().st_size<=0:
        raise ValueError('Empty physical event trace')
    if digest(src)!=receipt.get('source_trace_sha256') or digest(dst)!=receipt.get('candidate_trace_sha256'):
        raise ValueError('Physical tape bytes differ from signed receipt values')
    checked=compare(src,dst,abs_tol=1e-7,rel_tol=1e-8,minimum_records=minimum_records)
    if checked['comparison_records']!=receipt.get('comparison_records'):
        raise ValueError('Record counts disagree with original comparison')
    if checked['identity']!=receipt.get('identity'):
        raise ValueError('Trace manifest differs from original comparison')
    if checked['source_trace_sha256']!=receipt['source_trace_sha256'] or checked['candidate_trace_sha256']!=receipt['candidate_trace_sha256']:
        raise ValueError('Trace hashes have changed')
    # A stored source/candidate identifier is not a substitute for original P9
    # provenance. Require independently hashed upstream source files elsewhere
    # in the acceptance bundle and the matching real source trace itself.
    return checked
