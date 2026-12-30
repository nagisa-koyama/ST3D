import glob
import os

import numpy as np
import torch
import torch.distributed as dist
import tqdm
from torch.nn.utils import clip_grad_norm_

from pcdet.models import load_data_to_gpu
from pcdet.utils import distill_utils

import wandb


def grad_accumulation_group(cur_it, total_it, steps):
    """(size, first, last) of the group that iteration `cur_it` of an epoch belongs to, for OPTIMIZATION.GRAD_ACCUM_STEPS.

    Groups do not cross an epoch, so a checkpoint never loses a half-filled one. The last group of an epoch can be
    smaller, and `size` is then its real size, so that the averaged gradient keeps its scale.
    """
    start = cur_it - cur_it % steps
    size = min(steps, total_it - start)
    return size, cur_it == start, cur_it == start + size - 1


def train_one_epoch(model, optimizer, train_loaders, model_func, lr_scheduler, accumulated_iter, optim_cfg,
                    rank, tbar, total_it_each_epochs, dataloader_iters, tb_log=None, leave_pbar=False, epoch_id=None,
                    model_teacher=None, distill_cfg=None):
    # dataloader_iter = dataloader_iters[0]
    assert(len(dataloader_iters) == len(train_loaders))
    assert(len(total_it_each_epochs) == len(train_loaders))

    # WD based weight with calibration to kitti.
    # wd_kitti_and_lyft = 0.9263759576340952
    # wd_kitti_and_nuscenes = 1.5917341303012047
    # wd_kitti_and_pandaset = 0.7142317325278063
    # wd_kitti_and_waymo = 0.016310214402112777
    # wd_sum = wd_kitti_and_lyft + wd_kitti_and_nuscenes
    # lyft_weight = (wd_sum - wd_kitti_and_lyft) / wd_sum
    # nuscenes_weight = (wd_sum - wd_kitti_and_nuscenes) / wd_sum
    # pandaset_weight = (wd_sum - wd_kitti_and_pandaset) / wd_sum
    # waymo_weight = (wd_sum - wd_kitti_and_waymo) / wd_sum

    for index in range(len(total_it_each_epochs)):
        if total_it_each_epochs[index] == len(train_loaders[index]):
            dataloader_iters[index] = iter(train_loaders[index])

    total_it_each_epochs_aggregated = sum(total_it_each_epochs)
    # Upsample smaller datasets.
    # total_it_each_epochs_aggregated = max(total_it_each_epochs)*len(total_it_each_epochs)
    print("total_it_each_epochs:", total_it_each_epochs)
    print("total_it_each_epochs_aggregated:", total_it_each_epochs_aggregated)
    if rank == 0:
        pbar = tqdm.tqdm(total=total_it_each_epochs_aggregated, leave=leave_pbar, desc='train', dynamic_ncols=True)

    # Opt-in (absent = 1 = one update per batch). With N, the gradients of N successive batches are averaged before one
    # clipped update, so N x (total batch) frames count per update while BatchNorm still sees one GPU's batch, as on N
    # times as many GPUs without SyncBN. The LR schedule keeps running per batch over the same number of frames.
    accum_steps = int(optim_cfg.get('GRAD_ACCUM_STEPS', 1))
    assert accum_steps >= 1, 'GRAD_ACCUM_STEPS must be at least 1, got %d' % accum_steps
    assert accum_steps == 1 or not optim_cfg.get('BACKWARD_TOGETHER', None), \
        'GRAD_ACCUM_STEPS and BACKWARD_TOGETHER both decide when the weights are updated: use one'

    loss_total = None
    draw_scene = True
    for cur_it in range(total_it_each_epochs_aggregated):
        # Equal dataset-weight sampling.
        # dataset_index = cur_it % len(dataloader_iters)

        random_0to1 = np.random.rand()

        # Equal sample-weight sampling.
        accum_rate = 0.0
        dataset_index = None
        for index in range(len(total_it_each_epochs)):
            accum_rate += total_it_each_epochs[index] / total_it_each_epochs_aggregated
            if random_0to1 <= accum_rate:
                dataset_index = index
                break
        assert dataset_index is not None, "dataset_index is None, random_0to1: {}".format(random_0to1)

        # WD weighted dataset sampling.
        # if random_0to1 < lyft_weight:
        #     dataset_index = 0
        # else:
        #     dataset_index = 1

        dataset_ontology = train_loaders[dataset_index].dataset.dataset.dataset_ontology

        try:
            batch = next(dataloader_iters[dataset_index])
        except StopIteration:
            dataloader_iters[dataset_index] = iter(train_loaders[dataset_index])
            batch = next(dataloader_iters[dataset_index])
            print('new iters')

        lr_scheduler.step(accumulated_iter)

        try:
            cur_lr = float(optimizer.lr)
        except:
            cur_lr = optimizer.param_groups[0]['lr']

        model.train()

        # LiDAR Distillation: the loader hands back [student_batch, teacher_batch] for the same
        # augmented frame at two beam resolutions (dataset.py::_split_for_beam_distillation).
        teacher_batch = None
        if distill_cfg is not None:
            assert isinstance(batch, list) and len(batch) == 2, (
                'DISTILL is configured but the loader yielded a single batch. The source '
                'DATA_CONFIG needs a BEAM_DISTILL block for its dataset to produce '
                '(student, teacher) pairs.')
            batch, teacher_batch = batch

        outputs = model_func(model, batch)
        if len(outputs) == 2:
            loss = outputs[0]
            tb_dict = outputs[1]
            disp_dict = None
        elif len(outputs) in [3, 4]:
            loss = outputs[0]
            tb_dict = outputs[1]
            disp_dict = outputs[2]
        else:
            raise ValueError('incompatible outputs with length {}'.format(len(outputs)))

        loss_distill = None
        if distill_cfg is not None:
            # `batch` is the same dict the forward just ran, and every module mutates it in place,
            # so the student's BEV feature map is already in it - no detector needs to return it.
            # (The reference patches four detectors and three ROI heads to hand `batch_dict` back.)
            load_data_to_gpu(teacher_batch)
            teacher_batch = distill_utils.forward_to_bev(model_teacher, teacher_batch)
            dataset = train_loaders[dataset_index].dataset.dataset
            loss_distill = distill_utils.bev_imitation_loss(
                batch, teacher_batch,
                mode=distill_cfg.get('MODE', 'gt'),
                point_cloud_range=dataset.point_cloud_range,
                voxel_size=dataset.voxel_size,
                grid_size=dataset.grid_size,
                normalization=distill_cfg.get('NORMALIZATION', 'reference'),
            )
            loss = loss + distill_cfg.get('WEIGHT', 1.0) * loss_distill

        # Loss weighting.
        # if dataset_ontology == 'lyft':
        #     loss = loss * (wd_kitti_and_nuscenes / (wd_kitti_and_lyft + wd_kitti_and_nuscenes))
        # elif dataset_ontology == 'nuscenes':
        #     loss = loss * (wd_kitti_and_lyft / (wd_kitti_and_lyft + wd_kitti_and_nuscenes))

        backward_together = optim_cfg.get('BACKWARD_TOGETHER', None)
        if backward_together:
            if dataset_index == 0:
                # Reset grad only when first dataset is pulled in.
                # This will behave as grad accumulation.
                optimizer.zero_grad()
                loss_total = loss
            else:
                loss_total += loss
            if dataset_index == len(dataloader_iters) - 1:
                # Update params only when final dataset is pulled in.
                loss_total.backward() # Fixed on Nov 2nd, 2024.
                clip_grad_norm_(model.parameters(), optim_cfg.GRAD_NORM_CLIP)
                optimizer.step()
                if disp_dict is not None:
                    disp_dict.update({'loss total': loss_total.item(), 'lr': cur_lr})
        else:
            group_size, group_first, group_last = grad_accumulation_group(cur_it, total_it_each_epochs_aggregated, accum_steps)
            if group_first:
                optimizer.zero_grad()
            loss_total = loss
            (loss_total / group_size if group_size > 1 else loss_total).backward()
            if group_last:
                clip_grad_norm_(model.parameters(), optim_cfg.GRAD_NORM_CLIP)
                optimizer.step()
            if disp_dict is not None:
                disp_dict.update({'loss ' + dataset_ontology: loss.item(), 'lr': cur_lr})

        accumulated_iter += 1

        # log to console and tensorboard
        if rank == 0:
            pbar.update()
            pbar.set_postfix(dict(total_it=accumulated_iter))
            if disp_dict is not None:
                tbar.set_postfix(disp_dict)
            tbar.refresh()

            if epoch_id is not None:
                wandb.log({'train/' + 'epoch': epoch_id})

            wandb.log({'train/' + dataset_ontology + '/loss': loss})
            wandb.log({'train/' + dataset_ontology + '/learning_rate': cur_lr})
            if loss_distill is not None:
                # Logged separately from 'loss', which already includes it: a distillation run whose
                # imitation term is silently zero (every box out of range, or a student that is
                # really the teacher) is otherwise indistinguishable from a plain source-only run.
                wandb.log({'train/' + dataset_ontology + '/loss_distill': loss_distill})
            if backward_together == True:
                if dataset_index ==  len(dataloader_iters) - 1:
                    wandb.log({'train/loss': loss_total})
            else:
                wandb.log({'train/loss': loss})

            for key, val in tb_dict.items():
                wandb.log({'train/' + dataset_ontology + '/' + key: val})

            if draw_scene == False:
                import mayavi.mlab as mlab
                mlab.options.offscreen = True
                first_elem_index = 0
                first_elem_mask = batch['points'][:, 0] == first_elem_index
                train_loaders[dataset_index].dataset.dataset.__vis__(
                    points=batch['points'][first_elem_mask, 1:], gt_boxes=batch['gt_boxes'][first_elem_index],
                    ref_boxes=tb_dict[first_elem_index]['pred_boxes'],
                    ref_scores=tb_dict[first_elem_index]['pred_scores']
                )
                filename = "scene_epoch{}_{}.png".format(epoch_id, dataset_ontology)
                mlab.savefig(filename=filename)
                wandb.save(filename)
                wandb.log({'train/{}/scene'.format(dataset_ontology): wandb.Image(filename)})

    if rank == 0:
        pbar.close()
    return accumulated_iter


def train_model(model, model_teacher, optimizer, train_loaders, target_loader, model_func, lr_scheduler, optim_cfg,
                start_epoch, total_epochs, start_iter, rank, tb_log, ckpt_save_dir, ps_label_dir,
                source_samplers=None, target_sampler=None, lr_warmup_scheduler=None, ckpt_save_interval=1,
                max_ckpt_save_num=50, merge_all_iters_to_one_epoch=False, logger=None, ema_model=None,
                distill_cfg=None):
    accumulated_iter = start_iter
    if distill_cfg is not None:
        assert model_teacher is not None, (
            'DISTILL is configured but no teacher model was built. A distillation run needs '
            '--pretrained_model_teacher pointing at the higher-beam checkpoint.')
        # Frozen for the whole run, unlike self-training's teacher: LiDAR Distillation's teacher is
        # the previous stage's converged model and the curriculum advances by launching the next
        # stage against it, not by updating it in place.
        for param in model_teacher.parameters():
            param.requires_grad_(False)
    with tqdm.trange(start_epoch, total_epochs, desc='epochs', dynamic_ncols=True, leave=(rank == 0)) as tbar:
        total_it_each_epochs = list()
        for train_loader in train_loaders:
            total_it_each_epoch = len(train_loader)
            if merge_all_iters_to_one_epoch:
                assert hasattr(train_loader.dataset, 'merge_all_iters_to_one_epoch')
                train_loader.dataset.dataset.merge_all_iters_to_one_epoch(merge=True, epochs=total_epochs)
                total_it_each_epoch = len(train_loader) // max(total_epochs, 1)
            total_it_each_epochs.append(total_it_each_epoch)

        dataloader_iters = [iter(train_loader) for train_loader in train_loaders]
        for cur_epoch in tbar:
            if source_samplers is not None:
                for index in range(len(source_samplers)):
                    if source_samplers[index] is not None:
                        source_samplers[index].set_epoch(cur_epoch)

            # train one epoch
            if lr_warmup_scheduler is not None and cur_epoch < optim_cfg.WARMUP_EPOCH:
                cur_scheduler = lr_warmup_scheduler
            else:
                cur_scheduler = lr_scheduler
            accumulated_iter = train_one_epoch(
                model, optimizer, train_loaders, model_func,
                lr_scheduler=cur_scheduler,
                accumulated_iter=accumulated_iter, optim_cfg=optim_cfg,
                rank=rank, tbar=tbar, tb_log=tb_log,
                leave_pbar=(cur_epoch + 1 == total_epochs),
                total_it_each_epochs=total_it_each_epochs,
                dataloader_iters=dataloader_iters,
                epoch_id=cur_epoch,
                model_teacher=model_teacher,
                distill_cfg=distill_cfg
            )

            # save trained model
            trained_epoch = cur_epoch + 1
            if trained_epoch % ckpt_save_interval == 0:
                if dist.is_initialized():
                    dist.barrier()  # wait for all ranks before checkpoint saving
                if rank == 0:
                    ckpt_list = glob.glob(str(ckpt_save_dir / 'checkpoint_epoch_*.pth'))
                    ckpt_list.sort(key=os.path.getmtime)

                    if ckpt_list.__len__() >= max_ckpt_save_num:
                        for cur_file_idx in range(0, len(ckpt_list) - max_ckpt_save_num + 1):
                            os.remove(ckpt_list[cur_file_idx])

                    ckpt_name = ckpt_save_dir / ('checkpoint_epoch_%d' % trained_epoch)
                    print("ckpt_name:", ckpt_name)
                    save_checkpoint(
                        checkpoint_state(model, optimizer, trained_epoch, accumulated_iter), filename=ckpt_name,
                    )
                if dist.is_initialized():
                    dist.barrier()  # wait for rank 0 to finish saving
                


def model_state_to_cpu(model_state):
    model_state_cpu = type(model_state)()  # ordered dict
    for key, val in model_state.items():
        model_state_cpu[key] = val.cpu()
    return model_state_cpu


def checkpoint_state(model=None, optimizer=None, epoch=None, it=None):
    optim_state = optimizer.state_dict() if optimizer is not None else None
    if model is not None:
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model_state = model_state_to_cpu(model.module.state_dict())
        else:
            model_state = model.state_dict()
    else:
        model_state = None

    try:
        import pcdet
        version = 'pcdet+' + pcdet.__version__
    except:
        version = 'none'

    return {'epoch': epoch, 'it': it, 'model_state': model_state, 'optimizer_state': optim_state, 'version': version}


def save_checkpoint(state, filename='checkpoint'):
    if False and 'optimizer_state' in state:
        optimizer_state = state['optimizer_state']
        state.pop('optimizer_state', None)
        optimizer_filename = '{}_optim.pth'.format(filename)
        torch.save({'optimizer_state': optimizer_state}, optimizer_filename)

    filename = '{}.pth'.format(filename)
    torch.save(state, filename)
    # Save to local storage to reduce wandb strorage usage.
    wandb.save(filename)
    from pcdet.utils.ckpt_strip import strip_older_epochs
    strip_older_epochs(os.path.dirname(filename))
