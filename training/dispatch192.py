"""Isolated forward/gradient timing for future Agent-S. No training."""


def main(argv):
    from research.REBUILD192.s_benchmark import main as measure
    return measure(argv)
