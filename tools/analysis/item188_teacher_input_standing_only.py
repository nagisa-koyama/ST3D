"""Item 188 (experiments_md 20261003_05 §5): the pseudo-label teacher reads 7 Waymo clouds over +-1.5 s (N->W). Are the points of moving objects moved onto
their present box, or left out, so that only what stands still is accumulated?

Evaluation only. Item 186 gained with 7 clouds 0.5 s apart and true boxes, mostly on standing cars; item 187's last 5 or 10 clouds did not. The clouds here are
item 186's: the present one and those at +-0.5, +-1.0, +-1.5 s (pseudo-labels are made before training, so later clouds exist). Every 1.5 m range bin is thinned
at random to q x c times the recorded cloud's points, never below the recorded cloud (item 186's F). q = the teacher's training clouds over one Waymo cloud.
c = 0.80: the largest in steps of 0.05 at which at most 10 % of 100 Waymo TRAIN clouds hold more than 150,000 occupied voxels (the paper's limit; measured with
ego motion alone at commit afd00ed, /home/koyama/data/item187/superseded_11frames/limit.json, key W1: 10 % at 0.80, 13 % at 0.85). One c for every arm.

    S           the recorded cloud
    ego         ego motion alone (reference: what a moving object's trail costs)
    move-true   the labels move every object's points onto its present box (upper bound, ANALYSIS)
    move        without labels: as item 187's 10-box. Boxes = the teacher's stored detections above its pseudo-label cut; a moving object's points go onto
                its present box, a detection without a partner is left out unless it stands
    keep-true   the labels leave out the points of every object that is not where it is now (upper bound, ANALYSIS)
    keep        without labels: as `move`, but every such point is left out, none is moved, and ALL stored detections count, down to the detector's own
                output threshold: leaving out a few points too many costs little, a trail costs much. No threshold was compared
Without labels the clouds read ego poses and the teacher's own detections, nothing else.

    python analysis/item188_teacher_input_standing_only.py run --out DIR --seed 666 [--stride 4]      saves every 50 batches and goes on from there
    python analysis/item188_teacher_input_standing_only.py read --out DIR
"""
import argparse
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(TOOLS.parent))
import _init_path  # noqa: F401,E402

import numpy as np  # noqa: E402

import analysis.item187_teacher_input_labelfree as A  # noqa: E402

B = A.B
OFFSETS = tuple(o for o in B.OFFSETS if o)                              # -5, 5, -10, 10, -15, 15 frames of 0.1 s
ARMS = ('S', 'ego', 'move-true', 'move', 'keep-true', 'keep')
C = 0.80


def not_here_now(then, now, moved):
    """Labelled boxes of a neighbouring cloud (track -> box) whose object stands elsewhere in the present cloud, or has no label there. `moved`: track -> metres."""
    return [b for t, b in then.items() if t not in now or np.hypot(*(b[:2] - now[t][:2])) >= moved.get(t, 1.0)]


def leave_out(p, boxes, margin=A.MARGIN):
    """Which points of `p` lie in none of `boxes`."""
    keep = np.ones(len(p), bool)
    for b in boxes:
        near = np.flatnonzero(keep & (np.abs(p[:, 0] - b[0]) < 12) & (np.abs(p[:, 1] - b[1]) < 12)); keep[near[A.in_box(p[near], b, margin)[0]]] = False
    return keep


class Clouds(A.Clouds):
    """One item = the arms of one frame. Without labels: self.det (above the cut) for `move`, self.all_det for `keep`."""

    def __init__(self, ds, idx, q, seed, c=C):
        cut = A.CUT[seed]
        try:
            A.CUT[seed] = (0.0, 0.0, 0.0); super().__init__(ds, idx, q, seed, c); self.all_det = self.det; A.CUT[seed] = cut; super().__init__(ds, idx, q, seed, c)
        finally:
            A.CUT[seed] = cut
        self.arms = ARMS

    def boxes(self, info, det):
        """offset -> (boxes to act on in that cloud, index of the present detection or -1), and the present detections. Reads no label."""
        S_now = np.linalg.inv(np.asarray(info['pose'])); now = det[info['frame_id']]
        others = {o // 5: (A.to_present(det[i['frame_id']][0], S_now @ np.asarray(i['pose'])), det[i['frame_id']][1]) for o, i in A.neighbours(self.ds, info, OFFSETS).items()}
        who = A.partners(now, others); line, moving = A.tracks(now, others, who); return {5 * k: A.boxes_at(5 * k, line, moving, others, who, now) for k in others}, now[0]

    def clouds_around(self, info):
        """The recorded cloud and offset -> that cloud with the ego motion taken out."""
        S_now = np.linalg.inv(np.asarray(info['pose'])); return A.cloud(self.ds, info), {o: A.cloud(self.ds, i, S_now) for o, i in A.neighbours(self.ds, info, OFFSETS).items()}

    def without_labels(self, info, around):
        """offset -> the points that `move` and `keep` take from that cloud."""
        act, now = self.boxes(info, self.det); out = {'move': {}, 'keep': {}}
        for o, p in around.items():
            q, _, drop = A.handle(p, *act[o], now); out['move'][o] = q[~drop]
        act, _ = self.boxes(info, self.all_det); out['keep'] = {o: p[leave_out(p, act[o][0])] for o, p in around.items()}; return out

    def with_labels(self, info, around):
        """ANALYSIS: the same two operations by the labels."""
        from pcdet.datasets.motion_compensation import move_points_between_boxes
        S_now = np.linalg.inv(np.asarray(info['pose'])); now = self.ds._tracked_boxes(info, S_now); out = {'move-true': {}, 'keep-true': {}}
        for o, i in A.neighbours(self.ds, info, OFFSETS).items():
            then = self.ds._tracked_boxes(i, S_now); ped = {t: A.MOVED[1] for t, n in zip(i['annos']['obj_ids'], i['annos']['name']) if n == 'Pedestrian'}
            out['move-true'][o] = move_points_between_boxes(around[o], then, now); out['keep-true'][o] = around[o][leave_out(around[o], not_here_now(then, now, ped))]
        return out

    def build(self, info):
        one, around = self.clouds_around(info); parts = dict({'ego': around}, **self.without_labels(info, around), **self.with_labels(info, around)); r, key = A.rate(self.q, self.c, True), info['point_cloud']['sample_idx']
        return dict({'S': one}, **{a: A.thin(one, list(v.values()), r, self.shift, self.pcr, key) for a, v in parts.items()})


def make(logger, seed, out, stride=4, start=0, limit=None):
    c = B.make(logger, stride=1); return Clouds(c.ds, list(range(start, len(c.ds), stride))[:limit], c.q, seed)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['run', 'read']); p.add_argument('--out', type=Path, default=Path('/storage/item188')); p.add_argument('--seed', type=int, default=666); p.add_argument('--stride', type=int, default=4); p.add_argument('--start', type=int, default=0)
    p.add_argument('--batch', type=int, default=4); p.add_argument('--workers', type=int, default=11); p.add_argument('--limit', type=int, default=None); a = p.parse_args(); sys.path.insert(0, str(TOOLS / 'analysis')); a.out.mkdir(parents=True, exist_ok=True)
    A.run(a, make, ARMS, 'item188') if a.mode == 'run' else A.read(a, ARMS)
