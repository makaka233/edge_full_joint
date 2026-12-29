"""Exact replication requirement for H8 day-28 evaluation overlapping a commit."""
from .paired_runs import read, folder, digest, require

ORIGINAL = 'h8_dev_36_48'
REPEAT = 'h8_repeat_36_48'
FIRST_HASH = 'f79d31bc1fab47d05f2ad8afc582fec5de9a2e6bf32c650afd5f2a03ff848765'
SECOND_HASH = 'ed8a6ac8ca7591091c2cb59fd5a21d32806b856c2479507280f0462cf96db39f'


def without_time(data):
    return {g:[{k:v for k,v in row.items() if k not in {'actor_s','engine_s','wall_s'}}
               for row in rows] for g,rows in data.items()}


def aligned(first, second):
    """Only clocks and archival metadata may differ."""
    import numpy as np
    require(read(first/'sources.json')==read(second/'sources.json'), 'repeat model mismatch')
    require(read(first/'summary.json')['results']==read(second/'summary.json')['results'],
            'repeat summaries differ')
    hashes={}
    for i in range(36,44):
        require(without_time(read(first/f'{i}.json'))==without_time(read(second/f'{i}.json')),
                f'repeat record {i}')
        tape=f'{i}_h8_balance-48-base_0.npz'
        with np.load(first/tape,allow_pickle=False) as a,np.load(second/tape,allow_pickle=False) as b:
            require(set(a.files)==set(b.files) and len(a.files)==len(b.files)==18,'repeat tape keys')
            for k in a.files:
                x,y=a[k],b[k]
                require(x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),
                        f'repeat differs {i} {k}')
        hashes[tape]=[digest((p/tape).read_bytes()) for p in (first,second)]
    return hashes


def registered_directory(job,meta,locked):
    from . import admission_audit as audit
    if job['name']!=ORIGINAL:
        return audit.directory(job,meta,locked)
    first,second=folder(ORIGINAL),folder(REPEAT)
    require(digest((first/'run.json').read_bytes())==FIRST_HASH and
            digest((second/'run.json').read_bytes())==SECOND_HASH,'unknown original or repetition')
    old=read(first/'run.json')
    require(old['argv'][1:]==job['cmd'][4:],'unregistered original command')
    replay=dict(job,name=REPEAT,cmd=[REPEAT if w==ORIGINAL else w for w in job['cmd']])
    doc=audit.directory(replay,meta,locked)
    new=read(second/'run.json')
    require(old['dll']==new['dll'] and set(new['hashes'])-set(old['hashes'])=={'plain192.py'}
            and all(new['hashes'].get(k)==v for k,v in old['hashes'].items()),'changed original source')
    hashes=aligned(first,second)
    doc['provenance']['repeated']=dict(reason='original Git HEAD did not include geometry192.py',
          original_run_sha256=FIRST_HASH,original_head=old['revision'],tapes_sha256=hashes,
          original_wall=read(first/'summary.json')['wall'],only_new_directory_counts_once=REPEAT)
    return doc
