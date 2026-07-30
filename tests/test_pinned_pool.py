import torch

from second_jet_contact_measure.runtime.pinned_pool import PinnedTensorPool


def test_pinned_pool_reuses_fixed_capacity_without_aliasing_active_leases():
    pool = PinnedTensorPool(2, (4, 8), torch.float32)
    first = pool.acquire()
    second = pool.acquire()
    assert first.slot != second.slot
    first.tensor.fill_(1)
    second.tensor.fill_(2)
    pool.release(first)
    third = pool.acquire()
    assert third.slot == first.slot
    pool.release(second)
    pool.release(third)
    assert pool.report()["peak_leases"] == 2
    assert pool.report()["active_leases"] == 0
