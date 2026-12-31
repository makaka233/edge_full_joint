from simulation.association203 import verify_pair
from simulation.envelope203 import SEEDS


def test_association_pairing():
    for seed in SEEDS:
        verify_pair(seed)
