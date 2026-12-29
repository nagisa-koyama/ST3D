"""The scan order of PandaSet's forward sensor (device 1, PandarGT) as lines of consecutive azimuth steps, label-free
(experiments_md 20261003_05 §5 item 172).

The sensor has three sectors of about 20 deg side by side. They fire together and sweep back and forth in azimuth in steps
of about 0.107 deg while the elevation moves from the top of the field of view to its bottom once per frame. PandaSet stores
the returns in firing order. One back or forth sweep of one sector is therefore a run of returns whose azimuth changes by
one step at a time, as a line of a spinning sensor is, and a non-return leaves a step of two or more.

`sweep_ids` cuts the stored order into such runs:
  1. sector: the azimuth alone gives it except near the two borders (+-10 deg), where a return belongs to the middle sector
     at one end of its sweep or to the outer sector at the other end. The end is read from the neighbours in the stored
     order whose sector is certain: all sectors are at the same phase of the sweep at any time.
  2. sweep: within a sector a new run begins where the azimuth turns.
"""
import numpy as np

# the sensor in PandaSet ego axes (x right, y forward, z up), metres: fitted from line parallax on TRAIN clouds
# (/home/koyama/data/pcseg/render_study/sensor_models.json, (1.2202, -0.0013, 1.5727) in x forward, y left, z up)
ORIGIN_GT = np.array([0.001346, 1.220175, 1.572700])

OFFSET = np.array([-20.3, 0.0, 19.9])      # azimuth of the right, middle and left sector minus the sweep phase, deg
BORDER = (8.0, 12.0)                       # |azimuth| range where two sectors overlap


def sectors(az):
    """0 right, 1 middle, 2 left per return, given the azimuths (deg, about +x forward, left positive) in stored order."""
    az = np.asarray(az, dtype=np.float64)
    sec = np.where(np.abs(az) < BORDER[0], 1, np.where(az > 0, 2, 0))
    sure = (np.abs(az) < BORDER[0]) | (np.abs(az) > BORDER[1])
    if sure.all() or not sure.any():
        return sec
    i = np.arange(len(az))
    phase = np.interp(i, i[sure], (az - OFFSET[sec])[sure])      # of the sweep, about -10.3 .. +10.3 deg
    left, right = ~sure & (az > 0), ~sure & (az < 0)
    sec[left] = np.where(phase[left] > 0, 1, 2)                  # at +10 deg: the middle sector's end or the left's start
    sec[right] = np.where(phase[right] < 0, 1, 0)
    return sec


def sweep_ids(az):
    """One id per return: returns share it when the same sector took them in the same back or forth sweep."""
    az = np.asarray(az, dtype=np.float64)
    ids = np.zeros(len(az), dtype=np.int64)
    sec, base = sectors(az), 0
    for s in range(3):
        m = np.flatnonzero(sec == s)
        if len(m) == 0:
            continue
        sign = np.sign(np.diff(az[m]))
        nz = np.flatnonzero(sign)                                # equal azimuths continue the run
        turn = np.zeros(len(m), dtype=np.int64)
        turn[nz[1:][sign[nz[1:]] != sign[nz[:-1]]] + 1] = 1
        ids[m] = base + np.cumsum(turn)
        base = ids[m].max() + 1
    return ids
