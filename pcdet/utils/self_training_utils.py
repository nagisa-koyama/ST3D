from collections import Counter
import torch
import os
import glob
import tqdm
import wandb
import numpy as np
import torch.distributed as dist
import torchinfo
from pcdet.config import cfg
from pcdet.models import load_data_to_gpu
from pcdet.utils import common_utils, commu_utils, memory_ensemble_utils, ptsn_utils
import pickle as pkl
import re
from pcdet.models.model_utils.dsnorm import set_ds_target
from ..utils.ontology_mapping import get_ontology_mapping

PSEUDO_LABELS = {}
NEW_PSEUDO_LABELS = {}


def check_already_exsit_pseudo_label(ps_label_dir, start_epoch):
    """
    if we continue training, use this to directly
    load pseudo labels from exsiting result pkl

    if exsit, load latest result pkl to PSEUDO LABEL
    otherwise, return false and

    Args:
        ps_label_dir: dir to save pseudo label results pkls.
        start_epoch: start epoc
    Returns:

    """
    # support init ps_label given by cfg
    if start_epoch == 0 and cfg.SELF_TRAIN.get('INIT_PS', None):
        if os.path.exists(cfg.SELF_TRAIN.INIT_PS):
            init_ps_label = pkl.load(open(cfg.SELF_TRAIN.INIT_PS, 'rb'))
            PSEUDO_LABELS.update(init_ps_label)

            if cfg.LOCAL_RANK == 0:
                ps_path = os.path.join(ps_label_dir, "ps_label_e0.pkl")
                with open(ps_path, 'wb') as f:
                    pkl.dump(PSEUDO_LABELS, f)

            return cfg.SELF_TRAIN.INIT_PS

    ps_label_list = glob.glob(os.path.join(ps_label_dir, 'ps_label_e*.pkl'))
    if len(ps_label_list) == 0:
        return

    ps_label_list.sort(key=os.path.getmtime, reverse=True)
    for cur_pkl in ps_label_list:
        num_epoch = re.findall('ps_label_e(.*).pkl', cur_pkl)
        assert len(num_epoch) == 1

        # load pseudo label and return
        if int(num_epoch[0]) <= start_epoch:
            latest_ps_label = pkl.load(open(cur_pkl, 'rb'))
            PSEUDO_LABELS.update(latest_ps_label)
            return cur_pkl

    return None


def resume_pseudo_labels(ps_label_dir, start_epoch, ckpt=None):
    """Pseudo-labels for a self-training run that continues at `start_epoch`: (pkl loaded or None, labels in hand).

    train.py gives every run a NEW W&B directory, and ps_label_dir lives in it, so a run resumed with --ckpt starts with an
    empty ps_label dir. Its pseudo-labels are in the checkpoint's run (<run>/files/ckpt/x.pth -> <run>/files/ps_label).
    When this run's own dir has none, every rank reads the checkpoint run's latest ps_label_e<k>.pkl with k <= start_epoch,
    and rank 0 copies it here for the record. Before this (experiments_md 20261003_05 §5 item 49b, job 34902, 2026-11-22),
    the resumed row started with an empty pseudo-label dict and its first regeneration raised KeyError in the memory ensemble.

    `labels in hand` is True for a resumed run (start_epoch > 0) that holds its labels, so FROZEN_TEACHER_SINGLE_PASS goes
    on skipping the regenerations the uninterrupted run skipped. At start_epoch 0 it stays False (INIT_PS rows still run
    their epoch-0 pass, as before).
    """
    ps_pkl = check_already_exsit_pseudo_label(ps_label_dir, start_epoch)
    if ps_pkl is None and ckpt is not None and start_epoch > 0:
        prev = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(str(ckpt)))), 'ps_label')
        if os.path.isdir(prev) and os.path.abspath(prev) != os.path.abspath(str(ps_label_dir)):
            ps_pkl = check_already_exsit_pseudo_label(prev, start_epoch)
            if ps_pkl is not None and cfg.get('LOCAL_RANK', 0) == 0:
                import shutil
                shutil.copy2(ps_pkl, os.path.join(str(ps_label_dir), os.path.basename(ps_pkl)))
    return ps_pkl, (ps_pkl is not None and start_epoch > 0)


def save_pseudo_label_epoch(model, val_loader, rank, leave_pbar, ps_label_dir, cur_epoch):
    """
    Generate pseudo label with given model.

    Args:
        model: model to predict result for pseudo label
        val_loader: data_loader to predict pseudo label
        rank: process rank
        leave_pbar: tqdm bar controller
        ps_label_dir: dir to save pseudo label
        cur_epoch
    """
    # The pass reads the target with its own configured input features, which are the teacher's (the teacher and the
    # student share the target dataset). From a024ec7 (2025-05-03, for an x, y, z teacher over an x, y, z, intensity
    # student) until 2026-12-16 this function forced x, y, z here and never undid it: its "restore" re-bound the same
    # mutated encoder. With an x, y, z target that changed nothing. With an x, y, z, intensity target the voxel
    # generator, sized from the configured encoding, refused the 3-column points (spconv assert; experiments_md T05
    # §5 item 132, smoke 40246). tests/test_ps_pass_input_features.py.

    # DALI PTSN: the generation loader's dataset scales its points in the worker, so the boxes
    # coming back are in scaled metres and have to be divided by the same factor before anything
    # stores them. Read it off that dataset rather than from cfg a second time - a forward
    # transform and an inverse read from two places can drift apart. See pcdet/utils/ptsn_utils.py.
    ptsn_scale = float(getattr(val_loader.dataset.dataset, 'ptsn_scale', 1.0))

    val_dataloader_iter = iter(val_loader)
    total_it_each_epoch = len(val_loader)

    if rank == 0:
        pbar = tqdm.tqdm(total=total_it_each_epoch, leave=leave_pbar,
                         desc='generate_ps_e%d' % cur_epoch, dynamic_ncols=True)
        if ptsn_scale != 1.0:
            print('self-training: PTSN active, generating pseudo labels at input scale %.4f '
                  '(predicted boxes divided by it before storage)' % ptsn_scale)

    pos_ps_nmeter = common_utils.NAverageMeter(len(cfg.CLASS_NAMES))
    ign_ps_nmeter = common_utils.NAverageMeter(len(cfg.CLASS_NAMES))

    if cfg.SELF_TRAIN.get('DSNORM', None):
        model.apply(set_ds_target)

    model.eval()

    for cur_it in range(total_it_each_epoch):
        try:
            target_batch = next(val_dataloader_iter)
        except StopIteration:
            target_dataloader_iter = iter(val_loader)
            target_batch = next(target_dataloader_iter)

        # generate gt_boxes for target_batch and update model weights
        with torch.no_grad():
            load_data_to_gpu(target_batch)
            pred_dicts, ret_dict = model(target_batch)

        student_ontology = cfg.get('ONTOLOGY', None)
        pos_ps_batch_nmeters, ign_ps_batch_nmeters = save_pseudo_label_batch(
            target_batch, pred_dicts=pred_dicts,
            need_update=(cfg.SELF_TRAIN.get('MEMORY_ENSEMBLE', None) and
                         cfg.SELF_TRAIN.MEMORY_ENSEMBLE.ENABLED and
                         cur_epoch > 0),
            student_ontology=student_ontology,
            ptsn_scale=ptsn_scale
        )

        # log to console and tensorboard
        pos_ps_nmeter.update(pos_ps_batch_nmeters)
        ign_ps_nmeter.update(ign_ps_batch_nmeters)
        pos_ps_result = pos_ps_nmeter.aggregate_result()
        ign_ps_result = ign_ps_nmeter.aggregate_result()

        disp_dict = {'pos_ps_box': pos_ps_result, 'ign_ps_box': ign_ps_result}

        if rank == 0:
            pbar.update()
            pbar.set_postfix(disp_dict)
            pbar.refresh()

    if rank == 0:
        pbar.close()

    gather_and_dump_pseudo_label_result(rank, ps_label_dir, cur_epoch)


def gather_and_dump_pseudo_label_result(rank, ps_label_dir, cur_epoch):
    commu_utils.synchronize()

    if dist.is_initialized():
        part_pseudo_labels_list = commu_utils.all_gather(NEW_PSEUDO_LABELS)

        new_pseudo_label_dict = {}
        for pseudo_labels in part_pseudo_labels_list:
            new_pseudo_label_dict.update(pseudo_labels)

        NEW_PSEUDO_LABELS.update(new_pseudo_label_dict)

    # dump new pseudo label to given dir
    if rank == 0:
        ps_path = os.path.join(ps_label_dir, "ps_label_e{}.pkl".format(cur_epoch))
        with open(ps_path, 'wb') as f:
            pkl.dump(NEW_PSEUDO_LABELS, f)

    commu_utils.synchronize()
    PSEUDO_LABELS.clear()
    PSEUDO_LABELS.update(NEW_PSEUDO_LABELS)
    teacher_class_names_concat = []
    for frame_id, pseudo_label in PSEUDO_LABELS.items():
        if 'teacher_classes' in pseudo_label:
            teacher_class_names_concat.extend(pseudo_label['teacher_classes'])
    # print("len(PSEUDO_LABELS.keys()):", len(PSEUDO_LABELS.keys()))
    # print("len(teacher_class_names_concat):", len(teacher_class_names_concat))
    # print(Counter(teacher_class_names_concat))
    if rank == 0:
        wandb.log({'train/ps_labels_total': len(teacher_class_names_concat)})
        for key, value in Counter(teacher_class_names_concat).items():
            wandb.log({'train/ps_labels_{}'.format(key): value})

    NEW_PSEUDO_LABELS.clear()


def range_cuts(pred_boxes, pred_labels, by_range):
    """Per box, the cut of its class and x-y range bin (experiments_md 20261003_05 §5 item 63). `by_range.EDGES` are the
    bins' lower edges from 0 (the last bin is open); `by_range.CUTS[class - 1][bin]`. Labels must be 1-based positives."""
    labels = np.asarray(pred_labels)
    if labels.size and labels.min() < 1:
        raise ValueError('range_cuts: labels must be positive class indices, got %s' % labels.min())
    edges = np.asarray(by_range.EDGES, dtype=np.float64)
    table = np.asarray(by_range.CUTS, dtype=np.float64)
    if edges[0] != 0 or np.any(np.diff(edges) <= 0) or table.shape[1] != edges.size:
        raise ValueError('THRESH_BY_RANGE: EDGES must rise from 0 and CUTS hold one value per class and bin')
    if labels.size and labels.max() > table.shape[0]:
        raise ValueError('range_cuts: label %d has no row in CUTS' % labels.max())
    rho = np.hypot(pred_boxes[:, 0], pred_boxes[:, 1])
    b = np.searchsorted(edges, rho, side='right') - 1
    return table[labels - 1, b]


def save_pseudo_label_batch(input_dict,
                            pred_dicts=None,
                            need_update=True,
                            student_ontology=None,
                            ptsn_scale=1.0):
    """
    Save pseudo label for give batch.
    If model is given, use model to inference pred_dicts,
    otherwise, directly use given pred_dicts.

    Args:
        input_dict: batch data read from dataloader
        pred_dicts: Dict if not given model.
            predict results to be generated pseudo label and saved
        need_update: Bool.
            If set to true, use consistency matching to update pseudo label
        ptsn_scale: float. DALI PTSN input scale the generation loader applied to the points.
            Predicted boxes arrive in that scaled frame and are divided by it here, so everything
            downstream - thresholding, memory ensembling, the stored labels - is in target metres.
    """
    pos_ps_nmeter = common_utils.NAverageMeter(len(cfg.CLASS_NAMES))
    ign_ps_nmeter = common_utils.NAverageMeter(len(cfg.CLASS_NAMES))

    # If teacher model is given, use ontology mapping to convert teacher class to student class.
    if cfg.SELF_TRAIN.get('MODEL_TEACHER', None):
        teacher_class_names = cfg.SELF_TRAIN.MODEL_TEACHER.get('CLASS_NAMES', None)
        teacher_ontology = cfg.SELF_TRAIN.MODEL_TEACHER.get('ONTOLOGY', None)
    else:
        teacher_class_names = cfg.get('CLASS_NAMES', None)
        teacher_ontology = cfg.get('ONTOLOGY', None)
    student_class_names = cfg.get('CLASS_NAMES', None)

    ontology_mapping_teacher_to_student = get_ontology_mapping(teacher_ontology, student_ontology)

    batch_size = len(pred_dicts)
    for b_idx in range(batch_size):
        pred_cls_scores = pred_iou_scores = None
        if 'pred_boxes' in pred_dicts[b_idx]:
            # Exist predicted boxes passing self-training score threshold
            pred_boxes = pred_dicts[b_idx]['pred_boxes'].detach().cpu().numpy()
            # Undo the PTSN input scaling. No-op at 1.0, which is every non-PTSN run.
            pred_boxes = ptsn_utils.unscale_boxes(pred_boxes, ptsn_scale)
            pred_labels = pred_dicts[b_idx]['pred_labels'].detach().cpu().numpy()

            # print("pred_labels:", pred_labels)
            # print("type(pred_labels):", type(pred_labels))
            # print("type(pred_labels - 1):", type(pred_labels - 1))
            # print("teacher_class_names:", teacher_class_names)
            # print("type(teacher_class_names):", type(teacher_class_names))
            # print("pred_teacher_labels:", pred_labels)
            pred_teacher_classes = np.array(teacher_class_names)[pred_labels - 1]
            # print("pred_teacher_classes:", pred_teacher_classes)
            pred_student_classes = [ontology_mapping_teacher_to_student[teacher_class] for teacher_class in pred_teacher_classes]
            pred_student_labels = [student_class_names.index(student_class) + 1 for student_class in pred_student_classes]
            # print("pred_student_classes:", pred_student_classes)
            # print("pred_student_labels:", pred_student_labels)
            pred_labels = np.array(pred_student_labels)
            # print("pred_student_labels:", pred_labels)

            # print('pred_dicts[b_idx].keys():', pred_dicts[b_idx].keys())
            pred_scores = pred_dicts[b_idx]['pred_scores'].detach().cpu().numpy()
            if 'pred_cls_scores' in pred_dicts[b_idx]:
                pred_cls_scores = pred_dicts[b_idx]['pred_cls_scores'].detach().cpu().numpy()
            if 'pred_iou_scores' in pred_dicts[b_idx]:
                pred_iou_scores = pred_dicts[b_idx]['pred_iou_scores'].detach().cpu().numpy()

            # SELF_TRAIN.THRESH_BY_RANGE (ANALYSIS, experiments_md 20261003_05 §5 item 63; absent = unchanged): one cut per
            # class and x-y range bin of the box centre replaces NEG_THRESH and SCORE_THRESH; no ignore band.
            by_range = cfg.SELF_TRAIN.get('THRESH_BY_RANGE', None)
            if by_range and len(pred_labels) > 0:
                remain_mask = pred_scores >= range_cuts(pred_boxes, pred_labels, by_range)
                pred_labels = pred_labels[remain_mask]
                pred_scores = pred_scores[remain_mask]
                pred_boxes = pred_boxes[remain_mask]
                pred_cls_scores = pred_cls_scores[remain_mask] if 'pred_cls_scores' in pred_dicts[b_idx] else pred_scores
                pred_iou_scores = pred_iou_scores[remain_mask] if 'pred_iou_scores' in pred_dicts[b_idx] else pred_scores
                pred_teacher_classes = pred_teacher_classes[remain_mask]
            # remove boxes under negative threshold
            elif cfg.SELF_TRAIN.get('NEG_THRESH', None) and len(pred_labels) > 0:
                labels_remove_scores = np.array(cfg.SELF_TRAIN.NEG_THRESH)[pred_labels - 1]
                remain_mask = pred_scores >= labels_remove_scores
                # print("labels_remove_scores:", labels_remove_scores)
                # print("pred_scores:", pred_scores)
                # print("remain_mask:", remain_mask)
                pred_labels = pred_labels[remain_mask]
                pred_scores = pred_scores[remain_mask]
                pred_boxes = pred_boxes[remain_mask]
                if 'pred_cls_scores' in pred_dicts[b_idx]:
                    pred_cls_scores = pred_cls_scores[remain_mask]
                else:
                    pred_cls_scores = pred_scores
                if 'pred_iou_scores' in pred_dicts[b_idx]:
                    pred_iou_scores = pred_iou_scores[remain_mask]
                else:
                    pred_iou_scores = pred_scores
                pred_teacher_classes = pred_teacher_classes[remain_mask]


            if len(pred_labels) > 0 and not by_range:
                labels_ignore_scores = np.array(cfg.SELF_TRAIN.SCORE_THRESH)[pred_labels - 1]
                ignore_mask = pred_scores < labels_ignore_scores
                pred_labels[ignore_mask] = -pred_labels[ignore_mask]
                pred_teacher_classes[ignore_mask] = ["Ignored"] * ignore_mask.sum()

            gt_box = np.concatenate((pred_boxes,
                                     pred_labels.reshape(-1, 1),
                                     pred_scores.reshape(-1, 1)), axis=1)
            # print("pred_boxes:", pred_boxes)
            # print("pred_labels:", pred_labels)
            # print("pred_scores:", pred_scores)
            # print("pred_iou_scores:", pred_iou_scores)
            # print("pred_cls_scores:", pred_cls_scores)

        else:
            # no predicted boxes passes self-training score threshold
            gt_box = np.zeros((0, 9), dtype=np.float32)

        gt_infos = {
            'gt_boxes': gt_box,
            'cls_scores': pred_cls_scores,
            'iou_scores': pred_iou_scores,
            'memory_counter': np.zeros(gt_box.shape[0]),
            'teacher_classes': pred_teacher_classes
        }

        # record pseudo label to pseudo label dict
        if need_update:
            ensemble_func = getattr(memory_ensemble_utils, cfg.SELF_TRAIN.MEMORY_ENSEMBLE.NAME)
            gt_infos = memory_ensemble_utils.memory_ensemble(
                PSEUDO_LABELS[input_dict['frame_id'][b_idx]], gt_infos,
                cfg.SELF_TRAIN.MEMORY_ENSEMBLE, ensemble_func
            )
            # print("Count(teacher_classes):", Counter(gt_infos['teacher_classes']))

        # counter the number of ignore boxes for each class
        for i in range(ign_ps_nmeter.n):
            num_total_boxes = (np.abs(gt_infos['gt_boxes'][:, 7]) == (i+1)).sum()
            ign_ps_nmeter.update((gt_infos['gt_boxes'][:, 7] == -(i+1)).sum(), index=i)
            pos_ps_nmeter.update(num_total_boxes - ign_ps_nmeter.meters[i].val, index=i)

        NEW_PSEUDO_LABELS[input_dict['frame_id'][b_idx]] = gt_infos

    return pos_ps_nmeter, ign_ps_nmeter


def load_ps_label(frame_id, pseudo_labels=None):
    """
    :param frame_id: file name of pseudo label
    :param pseudo_labels: the dict to read from. The caller (DatasetTemplate.fill_pseudo_labels)
        passes the copy it CARRIES, which is what a DataLoader worker holds after being pickled
        into a fresh interpreter. Falls back to this module's global for callers that never set
        one - in the main process, or in a FORKED worker, the two are the same dict object.
    :return gt_box: loaded gt boxes (N, 9) [x, y, z, w, l, h, ry, label, scores]
    """
    # Why the parameter exists: under DDP the loader workers are SPAWNED (init_dist_pytorch forces
    # it), and a spawned worker re-imports this module, so its PSEUDO_LABELS is a fresh EMPTY dict
    # however full the main process's is. Reading the global there raised for every frame; the
    # dict has to travel with the dataset object instead. Under fork the global is inherited by
    # copy-on-write and the fallback keeps that path bit-identical.
    labels = pseudo_labels if pseudo_labels is not None else PSEUDO_LABELS
    if frame_id in labels:
        gt_box = labels[frame_id]['gt_boxes']
    else:
        print('pseudo label keys (%d): %s' % (len(labels), list(labels.keys())[:10]))
        raise ValueError(
            'Cannot find pseudo label for frame: %s (%d labels visible in this process%s)'
            % (frame_id, len(labels),
               '' if pseudo_labels is not None else
               '; reading the module global - in a SPAWNED worker that is always empty, so the '
               'dataset must carry the dict: DatasetTemplate.set_pseudo_labels'))

    return gt_box


# ---------------------------------------------------------------------------------------------------------------------
# ANALYSIS ONLY: the target's ground truth as FROZEN pseudo-labels ("PL-GT"; experiments_md 20261027_05, design T05 §5
# fixed 2026-10-27 23:05 after the user's approval). Reached only through DATA_CONFIG_TAR.ANALYSIS_TARGET_GT_AS_PSEUDO_
# LABELS (common_utils.ANALYSIS_TARGET_GT_KEY), absent from every method config. Target labels become training targets:
# such a row never selects or feeds a method value and is labelled analysis everywhere (memory: uda_legality_rule.md).
#
# The file is written once (tools/analysis/plgt_build_target_gt_pseudo_labels.py) as a WRAPPER
#   {'format': ANALYSIS_TARGET_GT_FORMAT, 'meta': {...}, 'labels': {frame_id: entry}}
# so that handing it to any other pseudo-label path (INIT_PS, a ps_label_e*.pkl) fails loudly on the first frame
# ("Cannot find pseudo label") instead of training on it. Each entry has the keys a teacher pass writes
# (save_pseudo_label_batch) plus the stored per-box point count the oracle's zero-point filter reads.
ANALYSIS_TARGET_GT_FORMAT = 'analysis_target_gt_as_pseudo_labels/v1'


def analysis_target_gt_pseudo_label_path(config):
    """The frozen target-GT pseudo-label file an ANALYSIS row names, or None (every other config)."""
    tar = config.get('DATA_CONFIG_TAR', None)
    if tar is None:
        return None
    return tar.get(common_utils.ANALYSIS_TARGET_GT_KEY, None) or None


def target_gt_to_pseudo_label_entry(names, boxes, num_points_in_gt, map_dataset_to_model, class_names,
                                    min_points=1, shift_coor=None):
    """One frame's TARGET ground truth -> one PSEUDO_LABELS entry, through the filters a target ORACLE's training labels
    pass in the loader (WaymoDataset.__getitem__ + DatasetTemplate.prepare_data, as job 26398 trained):
      1. 'unknown' dropped (common_utils.drop_info_with_name);
      2. dataset -> model ontology (Waymo: Vehicle -> Car, Pedestrian, Cyclist, Sign -> Misc); a name missing from the
         map raises, as the loader does;
      3. the zero-point filter on the STORED count: num_points_in_gt >= min_points (MIN_POINTS_OF_GT);
      4. names outside class_names dropped (Misc, i.e. Sign);
      5. SHIFT_COOR added to the centre, as __getitem__ adds it to every box.
    The RANGE filter is not applied here: the loader applies it online after augmentation
    (mask_points_and_boxes_outside_range), to these labels exactly as to the oracle's.

    Returns (entry, stats). entry['gt_boxes'] is (N, 9) float64 [x, y, z, dx, dy, dz, heading, label, score]: label
    in 1..C (MODEL vocabulary, never negative - no ignore band - and never IGNORE_CLASS_LABEL), score 1.0.
    """
    names = np.asarray(names)
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.size == 0:
        boxes = boxes.reshape(0, 7)
    npts = np.asarray(num_points_in_gt).reshape(-1)
    assert len(names) == len(boxes) == len(npts), (len(names), len(boxes), len(npts))
    assert boxes.shape[1] >= 7, boxes.shape
    stats = {'raw': len(names)}
    known = names != 'unknown'
    stats['unknown'] = int((~known).sum())
    unmapped = sorted(set(names[known].tolist()) - set(map_dataset_to_model))
    if unmapped:
        raise KeyError('target GT names %s are not in the dataset -> model ontology map %s'
                       % (unmapped, sorted(map_dataset_to_model)))
    model_names = np.array([map_dataset_to_model[n] if k else '' for n, k in zip(names.tolist(), known)],
                           dtype=object)
    has_points = npts >= min_points
    stats['empty'] = int((known & ~has_points).sum())
    in_classes = np.array([n in class_names for n in model_names.tolist()], dtype=bool)
    stats['other_class'] = int((known & has_points & ~in_classes).sum())
    keep = known & has_points & in_classes
    out = boxes[keep, :7].copy()
    if shift_coor is not None:
        out[:, 0:3] += np.asarray(shift_coor, dtype=np.float64)
    kept_names = model_names[keep].astype(str)
    labels = np.array([list(class_names).index(n) + 1 for n in kept_names.tolist()], dtype=np.float64)
    n = len(out)
    gt_box = np.concatenate([out, labels.reshape(-1, 1), np.ones((n, 1), dtype=np.float64)], axis=1)
    entry = {
        'gt_boxes': gt_box,
        'cls_scores': np.ones(n, dtype=np.float32),
        'iou_scores': np.ones(n, dtype=np.float32),
        'memory_counter': np.zeros(n, dtype=np.float64),
        'teacher_classes': np.array(kept_names.tolist(), dtype='<U10'),
        'num_points_in_gt': npts[keep].astype(np.int64),
    }
    for i, c in enumerate(class_names):
        stats['kept_' + c] = int((labels == i + 1).sum())
    stats['kept'] = n
    return entry, stats


def validate_target_gt_pseudo_labels(labels, class_names, min_points=1):
    """Refuse a target-GT pseudo-label dict that is not exactly what the PL-GT design asks for; return per-class counts.

    Every label is a positive class 1..C (no ignore band -1..-C, no IGNORE_CLASS_LABEL, no background 0), every score
    is 1.0, every box has positive extents and a finite pose, and every stored point count passed the zero-point
    filter. Sentinels are tested here, before training, because CenterHead reads any negative label as an ignore
    region (memory: bug_prevention_checklist.md, rule 1)."""
    c = len(class_names)
    counts = np.zeros(c, dtype=np.int64)
    for frame_id, e in labels.items():
        b = np.asarray(e['gt_boxes'])
        assert b.ndim == 2 and b.shape[1] == 9, (frame_id, b.shape)
        lab = b[:, 7]
        assert np.all(lab == np.round(lab)) and np.all((lab >= 1) & (lab <= c)), \
            ('%s: labels must be positive classes 1..%d (no ignore band, no %d, no 0), got %s'
             % (frame_id, c, common_utils.IGNORE_CLASS_LABEL, np.unique(lab).tolist()))
        assert np.all(b[:, 8] == 1.0), (frame_id, 'scores must be 1.0')
        assert np.all(np.isfinite(b[:, :7])) and np.all(b[:, 3:6] > 0), (frame_id, 'non-finite box or extent <= 0')
        npts = np.asarray(e['num_points_in_gt'])
        assert len(npts) == len(b) and np.all(npts >= min_points), (frame_id, 'point counts')
        for k in ('cls_scores', 'iou_scores', 'memory_counter', 'teacher_classes'):
            assert len(e[k]) == len(b), (frame_id, k)
        assert [class_names[int(l) - 1] for l in lab] == [str(t) for t in e['teacher_classes']], \
            (frame_id, 'teacher_classes disagree with the labels')
        counts += np.bincount(lab.astype(np.int64) - 1, minlength=c)
    return counts


def load_analysis_target_gt_pseudo_labels(path, class_names, min_points=1):
    """Read and validate the frozen PL-GT file; returns (labels, meta, per-class counts)."""
    with open(path, 'rb') as f:
        blob = pkl.load(f)
    assert isinstance(blob, dict) and blob.get('format') == ANALYSIS_TARGET_GT_FORMAT, \
        '%s is not a %s file' % (path, ANALYSIS_TARGET_GT_FORMAT)
    meta = blob['meta']
    assert list(meta['class_names']) == list(class_names), (meta['class_names'], list(class_names))
    labels = blob['labels']
    counts = validate_target_gt_pseudo_labels(labels, list(class_names), min_points=min_points)
    return labels, meta, counts


# ---------------------------------------------------------------------------------------------------------------------
# ANALYSIS ONLY: "PL-MATCH" (experiments_md 20261028_05; design T05 §5 item 23, fixed 2026-10-28 20:01 after the user's
# approval, experiments_md 2e78a9c). A self-training row's OWN stored pseudo-labels (27704's ps_label_e0.pkl) matched
# against the TARGET's ground truth, frozen, and served for the whole run in place of any teacher pass. Reached only
# through DATA_CONFIG_TAR.ANALYSIS_TARGET_PL_MATCH_PSEUDO_LABELS (common_utils.ANALYSIS_TARGET_PL_MATCH_KEY), absent
# from every method config. Target labels shape the training targets: such a row never selects or feeds a method value
# and is labelled analysis everywhere (memory: uda_legality_rule.md).
#
# Unlike PL-GT's file, this one KEEPS the pseudo-label sentinels: the ignore band (labels -1..-C) and the teacher's
# scores. The file is a wrapper {'format': ANALYSIS_PL_MATCH_FORMAT, 'meta': {...}, 'labels': {frame_id: entry}}, so
# any other pseudo-label path fails loudly on it. Each entry has the keys a teacher pass writes plus
#   num_points_in_gt (N,) int64: the GT's STORED count for a box whose geometry was replaced by a GT box (it is then
#       treated as PL-GT treats its GT boxes), and PL_MATCH_RECOUNT (-1) for every other box (an unmatched positive or
#       an ignore-band box), which the loader recounts on the loaded cloud exactly as the plain pseudo-label path does;
#   match_gt_index (N,) int64 (-1 = none) and match_bev_iou (N,) float64: the audit trail of the matching.
ANALYSIS_PL_MATCH_FORMAT = 'analysis_target_pl_match_pseudo_labels/v1'
PL_MATCH_RECOUNT = -1


def analysis_pl_match_pseudo_label_path(config):
    """The frozen PL-MATCH pseudo-label file an ANALYSIS row names, or None (every other config)."""
    tar = config.get('DATA_CONFIG_TAR', None)
    if tar is None:
        return None
    return tar.get(common_utils.ANALYSIS_TARGET_PL_MATCH_KEY, None) or None


def pl_match_greedy(ps_boxes, ps_labels, ps_scores, gt_boxes, gt_labels, num_classes, iou_fn, iou_thresh=0.5):
    """One-to-one greedy matching of POSITIVE pseudo-labels to GT, per class, by pseudo-label score (descending).

    For each class c in 1..num_classes, the positives with label == c are visited in descending score (stable for
    ties); each takes the not-yet-taken GT box of class c with the highest BEV IoU, if that IoU >= iou_thresh. A
    negative label (the ignore band -1..-C, or IGNORE_CLASS_LABEL) and label 0 are never matched; nor is a GT box of
    another class. iou_fn(a (P, 7), b (G, 7)) -> (P, G) BEV IoU.

    Returns (match (N,) int64 index into gt_boxes or -1, match_iou (N,) float64, 0 where unmatched).
    """
    ps_labels = np.asarray(ps_labels)
    n = len(ps_labels)
    match = np.full(n, -1, dtype=np.int64)
    match_iou = np.zeros(n, dtype=np.float64)
    gt_labels = np.asarray(gt_labels)
    for c in range(1, num_classes + 1):
        pos = np.where(ps_labels == c)[0]
        gidx = np.where(gt_labels == c)[0]
        if len(pos) == 0 or len(gidx) == 0:
            continue
        order = pos[np.argsort(-np.asarray(ps_scores)[pos], kind='stable')]
        iou = np.asarray(iou_fn(np.asarray(ps_boxes)[order, :7], np.asarray(gt_boxes)[gidx, :7]), dtype=np.float64)
        assert iou.shape == (len(order), len(gidx)), iou.shape
        taken = np.zeros(len(gidx), dtype=bool)
        for r, p in enumerate(order):
            row = np.where(taken, -1.0, iou[r])
            j = int(row.argmax())
            if row[j] >= iou_thresh:
                taken[j] = True
                match[p] = gidx[j]
                match_iou[p] = row[j]
    return match, match_iou


def pl_match_entry(ps_entry, gt_entry, num_classes, iou_fn, iou_thresh=0.5, drop_unmatched_positives=False):
    """One frame of a stored pseudo-label set -> one PL-MATCH entry (design T05 §5 item 23).

    MB (drop_unmatched_positives False): every matched positive takes its GT box (centre, size, heading, columns 0..6)
    and keeps its label and score; unmatched positives and the ignore band are unchanged; unmatched GT is NOT added.
    MB-FP (True): MB, plus every unmatched POSITIVE removed; the ignore band is unchanged.
    gt_entry is one PL-GT entry (labels 1..C, stored num_points_in_gt), i.e. the GT through PL-GT's filters.
    Returns (entry, info) with info = {'match', 'match_iou'} over the ORIGINAL pseudo-label rows.
    """
    b = np.asarray(ps_entry['gt_boxes'], dtype=np.float64)
    if b.size == 0:
        b = b.reshape(0, 9)
    g = np.asarray(gt_entry['gt_boxes'], dtype=np.float64)
    if g.size == 0:
        g = g.reshape(0, 9)
    lab = b[:, 7]
    match, match_iou = pl_match_greedy(b, lab, b[:, 8], g, g[:, 7], num_classes, iou_fn, iou_thresh)
    m = match >= 0
    out = b.copy()
    out[m, :7] = g[match[m], :7]
    npts = np.full(len(b), PL_MATCH_RECOUNT, dtype=np.int64)
    npts[m] = np.asarray(gt_entry['num_points_in_gt'], dtype=np.int64)[match[m]]
    keep = np.ones(len(b), dtype=bool)
    if drop_unmatched_positives:
        keep = ~((lab > 0) & ~m)

    def _sel(v, dtype=None):
        if v is None:
            return None
        v = np.asarray(v) if dtype is None else np.asarray(v, dtype=dtype)
        assert len(v) == len(b), (len(v), len(b))
        return v[keep]

    entry = {
        'gt_boxes': out[keep],
        'cls_scores': _sel(ps_entry.get('cls_scores', None)),
        'iou_scores': _sel(ps_entry.get('iou_scores', None)),
        'memory_counter': _sel(ps_entry.get('memory_counter', np.zeros(len(b)))),
        'teacher_classes': _sel(ps_entry.get('teacher_classes', None)),
        'num_points_in_gt': npts[keep],
        'match_gt_index': match[keep],
        'match_bev_iou': match_iou[keep],
    }
    return entry, {'match': match, 'match_iou': match_iou}


def validate_pl_match_pseudo_labels(labels, class_names, min_points=1):
    """Refuse a PL-MATCH pseudo-label dict that the design does not allow; return per-class counts.

    Allowed labels are the positives 1..C and the ignore band -1..-C, both integers. Refused: 0 (background / padding),
    IGNORE_CLASS_LABEL (-99), |label| > C, non-integers. Scores in (0, 1]; finite poses; extents > 0. num_points_in_gt
    is PL_MATCH_RECOUNT or a stored count >= min_points, and a stored count (a GT-replaced box) only on a POSITIVE (the
    ignore band is never matched). CenterHead reads any negative label as an ignore region and clips it away from every
    class channel (memory: bug_prevention_checklist.md, rule 1); this check makes sure nothing else reaches it.

    Returns a dict of (C,) int64 arrays: 'positive', 'ignore', 'gt_replaced'.
    """
    c = len(class_names)
    pos = np.zeros(c, dtype=np.int64)
    ign = np.zeros(c, dtype=np.int64)
    rep = np.zeros(c, dtype=np.int64)
    for frame_id, e in labels.items():
        b = np.asarray(e['gt_boxes'])
        assert b.ndim == 2 and b.shape[1] == 9, (frame_id, b.shape)
        lab = b[:, 7]
        ok = np.all(lab == np.round(lab)) and np.all((np.abs(lab) >= 1) & (np.abs(lab) <= c))
        assert ok, ('%s: labels must be positives 1..%d or the ignore band -1..-%d (no 0, no %d), got %s'
                    % (frame_id, c, c, common_utils.IGNORE_CLASS_LABEL, np.unique(lab).tolist()))
        s = b[:, 8]
        assert np.all(np.isfinite(s)) and np.all((s > 0) & (s <= 1)), (frame_id, 'scores must be in (0, 1]')
        assert np.all(np.isfinite(b[:, :7])) and np.all(b[:, 3:6] > 0), (frame_id, 'non-finite box or extent <= 0')
        npts = np.asarray(e['num_points_in_gt'])
        assert npts.ndim == 1 and len(npts) == len(b) and np.issubdtype(npts.dtype, np.integer), (frame_id, 'counts')
        stored = npts != PL_MATCH_RECOUNT
        assert np.all(npts[stored] >= min_points), (frame_id, 'a stored count below MIN_POINTS_OF_GT')
        assert not np.any(stored & (lab < 0)), (frame_id, 'an ignore-band box carries a stored GT count')
        for k in ('cls_scores', 'iou_scores', 'memory_counter', 'teacher_classes', 'match_gt_index', 'match_bev_iou'):
            if e.get(k, None) is not None:
                assert len(e[k]) == len(b), (frame_id, k)
        if e.get('match_gt_index', None) is not None:
            assert np.array_equal(np.asarray(e['match_gt_index']) >= 0, stored), \
                (frame_id, 'stored counts must sit exactly on the GT-replaced boxes')
        li = lab.astype(np.int64)
        pos += np.bincount(li[li > 0] - 1, minlength=c)
        ign += np.bincount(-li[li < 0] - 1, minlength=c)
        rep += np.bincount(li[stored] - 1, minlength=c)
    return {'positive': pos, 'ignore': ign, 'gt_replaced': rep}


def load_analysis_pl_match_pseudo_labels(path, class_names, min_points=1):
    """Read and validate a frozen PL-MATCH file; returns (labels, meta, counts dict)."""
    with open(path, 'rb') as f:
        blob = pkl.load(f)
    assert isinstance(blob, dict) and blob.get('format') == ANALYSIS_PL_MATCH_FORMAT, \
        '%s is not a %s file' % (path, ANALYSIS_PL_MATCH_FORMAT)
    meta = blob['meta']
    assert list(meta['class_names']) == list(class_names), (meta['class_names'], list(class_names))
    labels = blob['labels']
    counts = validate_pl_match_pseudo_labels(labels, list(class_names), min_points=min_points)
    return labels, meta, counts
