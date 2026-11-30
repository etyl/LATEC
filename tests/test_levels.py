"""The dyadic refinement schedule (``latec.levels``)."""

import numpy as np
import pytest

from latec.levels import iter_stage_plan, n_stages, stage_layouts, stage_masks

SCHEDULES = [
    ((24,), 3, 8),  # 1-D
    ((64, 48), 2, 4),
    ((33, 65), 4, 16),  # not a multiple of the stride
    ((19, 23, 17), 3, 8),
    ((17, 16, 16, 16, 16), 4, 16),  # rank 5
    ((64, 64), 5, 16),  # levels > log2(stride): the extra levels are empty
]


@pytest.mark.parametrize("shape,levels,stride", SCHEDULES)
def test_stages_partition_the_grid(shape, levels, stride):
    """Anchor + (2 ndim - 1) sub-stages per level (one per axis, one fused
    per weight >= 2), disjoint and exhaustive; the closed-form layout sizes
    their counts."""
    masks = stage_masks(shape, levels, stride)
    assert len(masks) == n_stages(len(shape), levels) == 1 + (2 * len(shape) - 1) * levels
    total = np.zeros(shape, int)
    for m in masks:
        total += m
    assert (total == 1).all()
    assert [lay.size for lay in stage_layouts(shape, levels, stride)] == [
        int(m.sum()) for m in masks
    ]


def test_weight1_stays_separate_weight2_plus_fuses():
    """3-D: one sub-stage per edge-midpoint axis, the three face-centre axis
    sets fused into one, then the cube interiors."""
    shape = (16, 16, 16)
    plan = list(iter_stage_plan(shape, 1, 2))
    assert [ax for _, _, ax in plan] == [(), (0,), (1,), (2,), (0, 1, 2), (0, 1, 2)]
    odd = [np.arange(n) % 2 == 1 for n in shape]
    faces = np.zeros(shape, bool)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        m = np.ones(shape, bool)
        for j in range(3):
            sel = odd[j] if j in (a, b) else ~odd[j]
            m &= sel.reshape([-1 if k == j else 1 for k in range(3)])
        faces |= m
    np.testing.assert_array_equal(plan[4][0], faces)


def test_anchor_geometry():
    anchor = stage_masks((32, 32), 3, 8)[0]
    assert anchor[0, 0] and anchor[8, 8] and anchor[0, 24]
    assert not anchor[0, 1] and not anchor[4, 8]
    assert anchor.sum() == 16


def test_bad_schedules_rejected():
    for shape, levels, stride in [
        ((64, 64), 0, 8),
        ((64, 64), 3, 7),  # stride not a power of two
        ((64, 64), 2, 16),  # levels < log2(stride): never reaches stride 1
        ((), 3, 8),
    ]:
        with pytest.raises(ValueError):
            stage_masks(shape, levels, stride)
