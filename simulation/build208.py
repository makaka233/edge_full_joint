"""Use the project compiler and isolate all generated artifacts by round."""
from simulation import build207

ROOT = build207.ROOT.with_name('REBUILD208')
LIB = ROOT / ('physical208' + build207.LIB.suffix)


def build(lib=LIB):
    build207.build(ROOT, lib)


if __name__ == '__main__':
    build()
