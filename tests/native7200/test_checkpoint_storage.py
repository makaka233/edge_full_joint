"""Zero-window checks for the checkpoint-only storage representation."""
import io
import zipfile

import numpy as np
import pytest
import torch

from edge_joint.native7200.native_bridge import SAMPLE_DTYPE
from edge_joint.native7200.training_checkpoint import save_learner
from edge_joint.native7200.training_records import replay_from_storage


@pytest.mark.parametrize('count',[0,1,4096])
def test_replay_byte_roundtrip_and_small_pickle(count):
    raw=np.random.default_rng(13).integers(256,size=count*SAMPLE_DTYPE.itemsize,dtype=np.uint8)
    records=raw.view(SAMPLE_DTYPE)
    expected=raw.tobytes()
    output=io.BytesIO()
    save_learner(dict(data=records,alias=records,other=np.arange(8)),output)
    with zipfile.ZipFile(output) as archive:
        assert archive.getinfo('archive/data.pkl').file_size<8192
        if count:
            assert archive.getinfo('archive/data/0').file_size==len(expected)
    assert raw.tobytes()==expected
    output.seek(0)
    result=torch.load(output,weights_only=False,map_location='cpu')
    assert result['data'].dtype==SAMPLE_DTYPE
    assert result['data'].tobytes()==expected
    assert result['data'] is result['alias']
    np.testing.assert_array_equal(result['other'],np.arange(8))


@pytest.mark.parametrize('broken',[
    torch.empty(7,dtype=torch.uint8), torch.empty(8,dtype=torch.float32),
    torch.empty(2,4,dtype=torch.uint8), torch.empty(16,dtype=torch.uint8)[::2]])
def test_corrupt_byte_view_rejected(broken):
    with pytest.raises(ValueError,match='packed replay'):
        replay_from_storage(broken,np.dtype('int32'),2)


def test_noncontiguous_arrays_preserve_their_contents():
    records=np.zeros(6,dtype=SAMPLE_DTYPE)
    records['owner']=np.arange(6)
    blob=io.BytesIO()
    save_learner(records[::2],blob)
    blob.seek(0)
    restored=torch.load(blob,weights_only=False)
    np.testing.assert_array_equal(restored,records[::2])
