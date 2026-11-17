import pytest
import torch
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard

from prime_rl.transports.weights.m2n.layout import source_layout


@pytest.mark.parametrize("fsdp,ep", [(2, 2), (2, 4), (4, 2), (8, 32)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_factored_view_preserves_ep_then_fsdp_ownership(fsdp, ep, dtype):
    shape = (fsdp * ep * 2, 3, 5)
    full = torch.arange(torch.tensor(shape).prod(), dtype=torch.float32).reshape(shape).to(dtype)
    layout = source_layout(shape, (fsdp, ep), (_StridedShard(0, split_factor=ep), Shard(0)))
    physical = full.view(layout.global_shape)
    for f in range(fsdp):
        for e in range(ep):
            # Independent oracle: EP slices the original model before FSDP.
            expected = full.chunk(ep, dim=0)[e].chunk(fsdp, dim=0)[f]
            actual = physical.chunk(fsdp, dim=1)[f].chunk(ep, dim=0)[e]
            assert actual.shape == layout.local_shape
            torch.testing.assert_close(actual.reshape_as(expected), expected, rtol=0, atol=0)
            assert actual.data_ptr() == expected.data_ptr()


def test_ordinary_layout_and_invalid_strided_cases():
    layout = source_layout((8, 16), (2, 4), (Shard(0), Shard(1)))
    assert layout.local_shape == (4, 4)
    assert source_layout((8,), (2,), (Replicate(),)).local_shape == (8,)
    with pytest.raises(ValueError, match="EP-first"):
        source_layout((8, 16), (2, 2), (_StridedShard(0, split_factor=4), Shard(0)))
    with pytest.raises(ValueError, match="uniformly sized"):
        source_layout((6, 16), (2, 2), (_StridedShard(0, split_factor=2), Shard(0)))
    with pytest.raises(ValueError, match="distinct"):
        source_layout((8, 16), (2, 2), (Shard(0), Shard(0)))
    with pytest.raises(ValueError, match="does not support"):
        source_layout((8, 16), (2,), (_StridedShard(0, split_factor=2),))
