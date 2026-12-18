# Copyright (c) OpenMMLab. All rights reserved.

from unittest.mock import MagicMock, patch

from lmdeploy.pytorch.paging.eviction_helper.recompute_eviction_helper import (
    RecomputeEvictionHelper,
)


def _make_helper():
    h = RecomputeEvictionHelper(
        block_manager=MagicMock(),
        block_trie=MagicMock(),
        state_manager=MagicMock(),
        load_coordinator=MagicMock(),
        is_ssm=True,
    )
    # KV-block capacity is already sufficient from the start.
    h.block_manager.num_required_blocks.return_value = 4
    h.block_manager.get_num_free_gpu_blocks.return_value = 100
    # The sequence being admitted does not already own a runtime state.
    h.state_manager.is_allocated.return_value = False
    # A runtime state slot becomes free only after the second candidate ('a')
    # is reclaimed; reclaiming the first one ('b') does not free one.
    h.block_trie.state_checkpoints.make_runtime_state_available.side_effect = [
        False,
        False,
        True,
    ]
    return h


def test_ssm_capacity_continues_past_candidate_without_state():
    """KV capacity must not short-circuit the search for a freeable state."""
    h = _make_helper()
    reclaimed = []

    def reclaim(seq):
        reclaimed.append(seq)
        return True

    with patch.object(h, '_reclaim_candidate', side_effect=reclaim), \
            patch.object(h, '_try_make_block_capacity', return_value=True):
        result = h.try_make_capacity_for(
            seq=object(), evictable_seqs=['b', 'a'], prealloc_size=0)

    assert result is True
    assert reclaimed == ['b', 'a']
