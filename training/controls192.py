"""Independent experiments outside the locked H3 sampling path."""
def main(argv):
    if argv and argv[0]=='coverage':
        from training.coverage192 import main as run_coverage
        return run_coverage(argv[1:])
    if argv and argv[0]=='drift':
        from training.drift192 import main as run_drift
        return run_drift(argv[1:])
    if argv and argv[0]=='fork':
        from training.fork192 import main as run_fork
        return run_fork(argv[1:])
    if argv and argv[0]=='shared':
        from training.linear192 import main as shared
        return shared(argv[1:])
    if argv and argv[0]=='collapse':
        from training.collapse192 import main as run
        return run(argv[1:])
    raise ValueError('expected a registered REBUILD192 control')
