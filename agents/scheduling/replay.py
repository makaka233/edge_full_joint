"""Packed stage replay restoration for independent, CPU-only checkpoint inspection."""

def replay_from_storage(storage, dtype, count):
    """Reconstruct the original structured array before StrictS.__setstate__.

    This file deliberately has no native library dependency, so CPU-only
    checkpoint inspection still works without a simulator installation.
    """
    import numpy as np
    raw = storage.numpy()
    if (raw.ndim != 1 or raw.dtype != np.uint8 or not raw.flags.c_contiguous
            or dtype.hasobject or dtype.itemsize <= 0 or count < 0
            or raw.nbytes != count * dtype.itemsize):
        raise ValueError('Invalid packed replay storage')
    return raw.view(dtype)
