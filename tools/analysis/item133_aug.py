"""Turn a check-only dataset's training augmentation off for good (experiments_md 20261003_05 §5 item 133).

`pcdet.datasets.point_calibration._augmentation_off` is a context manager: constructing it without `with` (or `__enter__`)
does nothing. Item 133's checks called it bare, so their "augmentation off" loaders still flipped, rotated and scaled the
world (found 2026-12-19 when the FR check 41177 failed: a 0.25-m box margin is not scale-invariant, so a few R9 points at
the margin changed side). Use augmentation_off(ds) in any dataset built only to be measured.
"""


def augmentation_off(ds):
    from pcdet.datasets.point_calibration import _augmentation_off
    cm = _augmentation_off(ds)
    assert cm.augmentor is not None, 'no data_augmentor on %r' % type(ds)
    cm.__enter__()
    assert cm.augmentor.data_augmentor_queue == [], 'the augmentor queue is not empty'
    return ds
