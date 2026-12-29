"""Independent experiments outside the locked H3 sampling path."""
def main(argv):
    if argv and argv[0]=='collapse':
        from training.collapse192 import main as run
        return run(argv[1:])
    raise ValueError('expected a registered REBUILD192 control')
