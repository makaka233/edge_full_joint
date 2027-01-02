"""Report all fully completed arms. Never impute a missing score."""
import sys
from simulation.audit205b import audit
from simulation.value205b import run


if __name__=='__main__':
    for p in ['development','additional','all']:
        audit(sys.argv[1],p,prefix='early_')
    run(sys.argv[1],'early_')
