"""Main study command for the independent, frozen conditional-choice study."""


def main(argv):
    from research.REBUILD192.prefix_cross import main as probe
    return probe(argv)
