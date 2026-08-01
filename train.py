'''
usage:
NCCL_TIMEOUT=360 CUDA_VISIBLE_DEVICES=3,4 python -m torch.distributed.launch --nproc_per_node=2 train.py --instance_seg --direction_pred --fusion_mode seg-masked-atten --align_fusion --dataroot ./dataset/nuScenes_trainval --prior_map_root ./satmap/prior_map_trainval --version v1.0-trainval --logdir /path/to/driver2map/new9
Remember to re-link the /sdmap dataset at 100x200 resolution
--resume --resume_checkpoint /path/to/driver2map/new6/model31.pt 
--hdmap_finetune
v1.0-mini dataset:
NCCL_TIMEOUT=360 CUDA_VISIBLE_DEVICES=2,7 python -m torch.distributed.launch --nproc_per_node=2 --master_port=29501 train.py  --resume --resume_checkpoint /path/to/driver2map/new6/model31.pt --instance_seg --direction_pred --fusion_mode seg-masked-atten --align_fusion --dataroot ./dataset/nuScenes_mini --prior_map_root ./satmap/prior_map_mini --version v1.0-mini --logdir /path/to/driver2map/new9 --nepochs=33 --bsz=1 --nworkers=2
--hdmap_finetune
'''

# Computation is very fast (ms-level); 3 GPUs are sufficient. I/O is the bottleneck that slows progress.
# "time" is computation time, excluding I/O time.

# In the model, prior_map refers to the satellite map
'''
2026-01-15 19:32:58: EVAL[ 4]:    IOU: [0.340 0.252 0.325]
2026-01-15 21:27:43: EVAL[ 5]:    IOU: [0.336 0.299 0.354]
EVAL[ 6]:    IOU: [0.400 0.350 0.390]
EVAL[ 8]:    IOU: [0.414 0.391 0.404]
EVAL[ 9]:    IOU: [0.436 0.398 0.432]
EVAL[10]:    IOU: [0.486 0.450 0.476]
EVAL[11]:    IOU: [0.484 0.444 0.472]
EVAL[12]:    IOU: [0.498 0.441 0.480]
EVAL[13]:    IOU: [0.483 0.441 0.474]
EVAL[14]:    IOU: [0.490 0.451 0.473]
EVAL[17]:    IOU: [0.492 0.467 0.482]  
EVAL[20]:    IOU: [0.483 0.460 0.483] 
EVAL[22]:    IOU: [0.499 0.480 0.490]
EVAL[24]:    IOU: [0.492 0.483 0.487]
2026-01-17 07:54:05: EVAL[29]:    IOU: [0.505 0.480 0.493]
'''


import os

os.environ['TMPDIR'] = '/path/to/driver2map/tmp'
os.environ['TMP'] = '/path/to/driver2map/tmp'
os.environ['TEMP'] = '/path/to/driver2map/tmp'

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import sys
import logging
from time import time
from tensorboardX import SummaryWriter
import argparse

import torch
from torch.optim.lr_scheduler import StepLR
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from loss import SimpleLoss, DiscriminativeLoss

from data.dataset import semantic_dataset, semantic_dataset_dist
from data.const import NUM_CLASSES
from evaluation.iou import get_batch_iou
from evaluation.angle_diff import calc_angle_diff
from model import get_model
from evaluate import onehot_encoding, eval_iou


def write_log(writer, ious, title, counter):
    writer.add_scalar(f'{title}/iou', torch.mean(ious[1:]), counter)

    for i, iou in enumerate(ious):
        writer.add_scalar(f'{title}/class_{i}/iou', iou, counter)


# def setup():
#     dist.init_process_group('nccl')


# def cleanup():
#     dist.destroy_process_group()

def load_checkpoint_for_resume(checkpoint_path, model, args, device_id, multi_gpu):
    """Standalone resume function; returns the resumed epoch."""
    checkpoint = torch.load(checkpoint_path, map_location=f'cuda:{device_id}' if multi_gpu else 'cuda')
    
    if multi_gpu:
        model.module.load_state_dict(checkpoint)
    else:
        model.load_state_dict(checkpoint)
    
    # Extract epoch from filename
    import re
    epoch_match = re.search(r'model(\d+)', checkpoint_path)
    start_epoch = int(epoch_match.group(1)) if epoch_match else 0
    
    print(f"Loaded checkpoint from epoch {start_epoch}")
    return start_epoch


def train(args):
    print("=" * 50)
    print("Received arguments:")
    print(f"resume: {args.resume}")
    print(f"resume_checkpoint: {args.resume_checkpoint}")
    print(f"All args: {vars(args)}")
    print("=" * 50)
    rank = 0
    if args.multi_gpu:
        dist.init_process_group('nccl')
        rank = dist.get_rank()
        pid = os.getpid()
        print(f'current pid:{pid}')
        print(f'current rank:{rank}')
        device_id = rank % torch.cuda.device_count()

        torch.cuda.set_device(rank)
        torch.cuda.empty_cache()

    if rank == 0:
        if not os.path.exists(args.logdir):
            os.mkdir(args.logdir)
        logging.basicConfig(filename=os.path.join(args.logdir, "results.log"),
                            filemode='w',
                            format='%(asctime)s: %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S',
                            level=logging.INFO)
        logging.getLogger('shapely.geos').setLevel(logging.CRITICAL)

        logger = logging.getLogger()
        logger.addHandler(logging.StreamHandler(sys.stdout))

    data_conf = {
        'num_channels': NUM_CLASSES + 1,
        'image_size': args.image_size,
        'xbound': args.xbound,
        'ybound': args.ybound,
        'zbound': args.zbound,
        'dbound': args.dbound,
        'thickness': args.thickness,
        'angle_class': args.angle_class,
    }

    if args.multi_gpu:
        train_loader, val_loader, train_sampler, val_sampler = semantic_dataset_dist(args.version, args.dataroot, args.prior_map_root, args.sd_map_root, data_conf, args.bsz, args.nworkers, args.multi_gpu, (args.satellite_img_w, args.satellite_img_h))
    else:
        train_loader, val_loader = semantic_dataset(args.version, args.dataroot, args.prior_map_root, args.sd_map_root, data_conf, args.bsz,
                                                args.nworkers, args.multi_gpu, (args.satellite_img_w, args.satellite_img_h))

    model = get_model(args.model, data_conf, args, args.instance_seg, args.embedding_dim, args.direction_pred, args.angle_class)
    
    if args.multi_gpu:
        model = model.to(device_id)
        model = DistributedDataParallel(model, device_ids=[device_id], find_unused_parameters=True)
    else:
        model.cuda()

    # Resume training logic
    start_epoch = 0
    if args.resume:

        if rank == 0:
            print(f"\nResuming training from {args.resume_checkpoint}")
        checkpoint = torch.load(args.resume_checkpoint, map_location=f'cuda:{device_id}' if args.multi_gpu else 'cuda')
        
        # Get the model state dict
        if args.multi_gpu:
            model_state_dict = model.module.state_dict()
        else:
            model_state_dict = model.state_dict()
        # Get the checkpoint state dict
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            checkpoint_state_dict = checkpoint['model']
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            checkpoint_state_dict = checkpoint['state_dict']
        else:
            checkpoint_state_dict = checkpoint  
        matched_params = 0
        matched_param_names = []
        missing_params = []
        unexpected_params = []
        
        for key in checkpoint_state_dict.keys():
            if key in model_state_dict:
                if model_state_dict[key].shape == checkpoint_state_dict[key].shape:
                    matched_params += 1
                    matched_param_names.append(key)
                else:
                    print(f"⚠️  Param shape does not match: {key} "
                        f"(model: {model_state_dict[key].shape}, "
                        f"checkpoint: {checkpoint_state_dict[key].shape})")
            else:
                unexpected_params.append(key)
        
        for key in model_state_dict.keys():
            if key not in checkpoint_state_dict:
                missing_params.append(key)
      
        total_model_params = len(model_state_dict)
        total_checkpoint_params = len(checkpoint_state_dict)
        
        if rank == 0:
            print("\n===================")
            print(f"checkpoint params total: {total_checkpoint_params}")
            print(f"model params total: {total_model_params}")
            print(f"loaded params count: {matched_params}")
            print(f"missing params count: {len(missing_params)}")
            print(f"unexpected params count: {len(unexpected_params)}")
            #Originally: 1235, fully loaded, without hdmap_finetune module
            #Later: total 1549, missing 314
            print("===================\n")

        if args.hdmap_finetune and len(missing_params)>0:
            finetune_checkpoint = './model/mae_head_and_seg_head.pt'
            if rank == 0:
                print(f"Loading additional HD Map component from {finetune_checkpoint}")
            try:
                hd_checkpoint = torch.load(finetune_checkpoint, 
                    map_location=f'cuda:{device_id}' if args.multi_gpu else 'cuda')
                    
                combined_state_dict = {}
                # Merge the two checkpoint state dicts; first add all params from the main checkpoint
                if isinstance(checkpoint, dict) and 'model' in checkpoint:
                    combined_state_dict.update(checkpoint['model'])
                elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                    combined_state_dict.update(checkpoint['state_dict'])
                else:
                    combined_state_dict.update(checkpoint)

                # Then add HD Map component params (overwrites params with the same name)
                if isinstance(hd_checkpoint, dict) and 'model' in hd_checkpoint:
                    processed_state_dict = hd_checkpoint['model']
                elif isinstance(hd_checkpoint, dict) and 'state_dict' in hd_checkpoint:
                    processed_state_dict = hd_checkpoint['state_dict']
                else:
                    processed_state_dict = hd_checkpoint
                update_params = {}
                for key, value in processed_state_dict.items():
                    if key.startswith('module.'):
                        new_key = key.replace('module.', 'mae_head.', 1)
                        update_params[new_key] = value
                    else:
                        update_params[key] = value
                combined_state_dict.update(update_params)
                    
                if rank == 0:
                    print(f"Combined checkpoint contains {len(combined_state_dict)} parameters\n")
                        
            except FileNotFoundError:
                if rank == 0:
                    print("Warning: mae_head_and_seg_head.pt not found, using only main checkpoint")
                combined_state_dict = checkpoint
            except Exception as e:
                if rank == 0:
                    print(f"Error loading mae_head_and_seg_head.pt: {e}, using only main checkpoint")
                combined_state_dict = checkpoint
        else:
            combined_state_dict = checkpoint

        if args.multi_gpu:
            model.module.load_state_dict(combined_state_dict, strict = False)
        else:
            model.load_state_dict(combined_state_dict, strict = False)

        if args.multi_gpu:
            current_state = model.module.state_dict()
        else:
            current_state = model.state_dict()
        missing_count = sum(1 for key in current_state.keys() if key not in combined_state_dict)
        if missing_count == 0:
            if rank == 0:
                print("✅ All model params loaded successfully.")
        else:
            print(f"❌ Still {missing_count} params not loaded.")
        #extract start epoch number:
        path = args.resume_checkpoint
        filename = path.split("/")[-1]          # extract filename 'model12.pt'
        name_without_ext = filename[:-3]       # strip '.pt' to get 'model12'
        epoch_str = name_without_ext.replace("model", "")  # strip 'model' to get '12'
        start_epoch = int(epoch_str)  + 1               # cast to int 12
        
        if rank == 0:
            print(f"\nRestart training from epoch {start_epoch}\n")

    if args.hdmap_finetune:
        for name, param in model.named_parameters():
            if 'mae_head' not in name: # only fine-tune the MAE module
                param.requires_grad = False
        finetune_lr = 5e-5
        if rank ==0:
            print(f"fine tuning: lr = {finetune_lr}\n")
    else:
        finetune_lr = args.lr

    opt = torch.optim.Adam(model.parameters(), lr=finetune_lr, weight_decay=args.weight_decay)
    sched = StepLR(opt, 10, 0.2)
    if rank==0:
        writer = SummaryWriter(logdir=args.logdir)
    
    loss_fn = SimpleLoss(args.pos_weight).to(device_id)
    embedded_loss_fn = DiscriminativeLoss(args.embedding_dim, args.delta_v, args.delta_d).to(device_id)
    direction_loss_fn = torch.nn.BCELoss(reduction='none').to(device_id)
    model.train()
    counter = 0
    last_idx = len(train_loader) - 1

    if rank == 0:
        print("All things ready to start training...\n")

    for epoch in range(start_epoch, args.nepochs):
        if args.multi_gpu:
            train_sampler.set_epoch(epoch)
            val_sampler.set_epoch(epoch)

        last_time = time()
        calc_time = 0.0
        for batchi, (imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans,
                     yaw_pitch_roll, semantic_gt, instance_gt, direction_gt, prior_map, sd_map) in enumerate(train_loader):
            # Note: car_trans is the vehicle position; trans is the camera translation relative to the vehicle
            #print(f"in train.py: prior_map = {prior_map.shape}, sd_map = {sd_map.shape}")
            # semantic_gt is the ground truth (HD Map)
            opt.zero_grad()
            t0 = time()
            semantic, embedding, direction = model(imgs.to(device_id), trans.to(device_id), rots.to(device_id), intrins.to(device_id),
                                                   post_trans.to(device_id), post_rots.to(device_id), lidar_data.to(device_id),
                                                   lidar_mask.to(device_id), car_trans.to(device_id), yaw_pitch_roll.to(device_id),
                                                   prior_map.to(device_id), sd_map.to(device_id))

            semantic_gt = semantic_gt.cuda().float()
            instance_gt = instance_gt.cuda()
            seg_loss = loss_fn(semantic, semantic_gt)
            if args.instance_seg:
                var_loss, dist_loss, reg_loss = embedded_loss_fn(embedding, instance_gt)
            else:
                var_loss = 0
                dist_loss = 0
                reg_loss = 0

            if args.direction_pred:
                direction_gt = direction_gt.cuda()
                lane_mask = (1 - direction_gt[:, 0]).unsqueeze(1)
                direction_loss = direction_loss_fn(torch.softmax(direction, 1), direction_gt)
                direction_loss = (direction_loss * lane_mask).sum() / (lane_mask.sum() * direction_loss.shape[1] + 1e-6)
                angle_diff = calc_angle_diff(direction, direction_gt, args.angle_class)
            else:
                direction_loss = 0
                angle_diff = 0

            final_loss = seg_loss * args.scale_seg + var_loss * args.scale_var + dist_loss * args.scale_dist + direction_loss * args.scale_direction
            final_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            opt.step()
            counter += 1
            calc_time += time() - t0

            if counter % 10 == 0 and rank == 0:
                used_time = time() - last_time
                last_time = time()
                
                # semantic_gt is the ground truth (HD Map)
                intersects, union = get_batch_iou(onehot_encoding(semantic), semantic_gt)
                iou = intersects / (union + 1e-7)
                logger.info(f"TRAIN[{epoch:>3d}]: [{batchi:>4d}/{last_idx}]    "
                            f"Time: total = {used_time:>7.3f} , calc = {calc_time:>7.3f}    "
                            f"Loss: {final_loss.item():>7.4f}    "
                            f"IOU: {np.array2string(iou[1:].numpy(), precision=3, floatmode='fixed')}")
                calc_time = 0
                write_log(writer, iou, 'train', counter)
                writer.add_scalar('train/step_time', used_time, counter)
                writer.add_scalar('train/seg_loss', seg_loss, counter)
                writer.add_scalar('train/var_loss', var_loss, counter)
                writer.add_scalar('train/dist_loss', dist_loss, counter)
                writer.add_scalar('train/reg_loss', reg_loss, counter)
                writer.add_scalar('train/direction_loss', direction_loss, counter)
                writer.add_scalar('train/final_loss', final_loss, counter)
                writer.add_scalar('train/angle_diff', angle_diff, counter)

        iou = eval_iou(model, val_loader, args)
        torch.distributed.barrier()
        if rank==0:
            logger.info(f"EVAL[{epoch:>2d}]:    "
                        f"IOU: {np.array2string(iou[1:].numpy(), precision=3, floatmode='fixed')}")
            # Class 0 is the background class
            write_log(writer, iou, 'eval', counter)
            model_name = os.path.join(args.logdir, f"model{epoch}.pt")

            ################
            if args.multi_gpu:
                state_dict = model.module.state_dict()
            else:
                state_dict = model.state_dict()
            
            total_params = 0
            total_size_mb = 0
            
            logger.info("=== Parameter statistics===")
            logger.info(f"Number of parameter tensors: {len(state_dict)}")
 
            for name, param in state_dict.items():
                # Compute parameter count
                num_params = param.numel()
                total_params += num_params
                # Compute parameter size (MB)
                param_size_mb = param.element_size() * num_params / (1024 * 1024)
                total_size_mb += param_size_mb
            
            logger.info(f"Total parameters: {total_params:,}")
            logger.info(f"Total size: {total_size_mb:.2f}MB")
            logger.info(f"Expected file size: ~{total_size_mb:.2f}MB")
            
            logger.info("=== Starting torch.save ===")
            save_start_time = time()
            
            try:
                torch.save(state_dict, model_name)
                save_end_time = time()
                save_duration = save_end_time - save_start_time
                
                if os.path.exists(model_name):
                    actual_file_size = os.path.getsize(model_name) / (1024 * 1024)
                    logger.info(f"\n{model_name} saved successfully!\n")
                    logger.info(f"Save duration: {save_duration:.2f} seconds")
                    logger.info(f"Actual file size: {actual_file_size:.2f}MB")
                    logger.info(f"Size difference: {abs(actual_file_size - total_size_mb):.2f}MB")
                else:
                    logger.error(f"ERROR: {model_name} was not created!")
                    
            except Exception as e:
                logger.error(f"ERROR during torch.save: {e}")
                import traceback
                logger.error(traceback.format_exc())
            ###########
            #logger.info(f"\n{model_name} saved\n")
        
        torch.distributed.barrier()
        model.train()
        sched.step()
    # cleanup()



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Driver2Map training.')
    # multi_gpu config
    parser.add_argument("--multi_gpu", type=bool, default=True)
    parser.add_argument("--local_rank", type=int, default=0)

    # fusion mode config
    parser.add_argument("--fusion_mode", type=str, default='seg-masked-atten', choices=['seg-masked-atten'])
    parser.add_argument('--align_fusion', action='store_true')
    parser.add_argument('--use_fine_align', dest='use_fine_align', action='store_true')
    parser.add_argument('--no_use_fine_align', dest='use_fine_align', action='store_false')
    parser.set_defaults(use_fine_align=True)

    # logging config
    parser.add_argument("--logdir", type=str, default='./logdir')

    # nuScenes config
    parser.add_argument('--dataroot', type=str, default='./dataset/nuScenes_trainval')
    parser.add_argument('--prior_map_root', type=str, default='./satmap/prior_map_trainval')
    parser.add_argument('--version', type=str, default='v1.0-trainval', choices=['v1.0-trainval', 'v1.0-mini'])
    parser.add_argument('--sd_map_root', type=str, default='./sdmap/')

    # model config
    parser.add_argument("--model", type=str, default='Driver2Map_cam')
    
    parser.add_argument("--hdmap_finetune", action = "store_true")
    # When --hdmap_finetune is set, enable the mae_head module and fine-tune the output (10~15 epochs)

    # training config
    parser.add_argument("--nepochs", type=int, default=45)
    parser.add_argument("--max_grad_norm", type=float, default=5.0) #5.0
    parser.add_argument("--pos_weight", type=float, default=4.0)  # originally 2.13
    parser.add_argument("--bsz", type=int, default=5) # batch size per GPU
    parser.add_argument("--nworkers", type=int, default=10)  # data loading workers per GPU (not across all GPUs)
    parser.add_argument("--lr", type=float, default=8e-4)  
    parser.add_argument("--weight_decay", type=float, default=5e-6) # default 1e-7

    # finetune config
    parser.add_argument('--finetune', action='store_true')
    #parser.add_argument('--modelf', type=str, default=None)

    # checkpoint config
    #parser.add_argument('--model_root', type=str, default='')
    #parser.add_argument('--backbone_model', type=str, default='')

    # data config
    parser.add_argument("--thickness", type=int, default=5)
    parser.add_argument("--image_size", nargs=2, type=int, default=[128, 352])
    parser.add_argument("--xbound", nargs=3, type=float, default=[-30.0, 30.0, 0.15])
    parser.add_argument("--ybound", nargs=3, type=float, default=[-15.0, 15.0, 0.15])
    parser.add_argument("--zbound", nargs=3, type=float, default=[-10.0, 10.0, 20.0])
    parser.add_argument("--dbound", nargs=3, type=float, default=[4.0, 45.0, 1.0])

    # embedding config
    parser.add_argument('--instance_seg', action='store_true')
    parser.add_argument("--embedding_dim", type=int, default=16)
    parser.add_argument("--delta_v", type=float, default=0.5)
    parser.add_argument("--delta_d", type=float, default=3.0)

    # direction config
    parser.add_argument('--direction_pred', action='store_true')
    parser.add_argument('--angle_class', type=int, default=36)

    # map prior config
    parser.add_argument('--satellite_img_h', type=int, default=200)
    parser.add_argument('--satellite_img_w', type=int, default=400)

    # loss config
    parser.add_argument("--scale_seg", type=float, default=1.0)
    parser.add_argument("--scale_var", type=float, default=1.0)
    parser.add_argument("--scale_dist", type=float, default=1.0)
    parser.add_argument("--scale_direction", type=float, default=0.2)

    parser.add_argument('--resume', action = "store_true")
    parser.add_argument('--resume_checkpoint', type=str, default='./logdir/model29.pt')
    args = parser.parse_args()
    train(args)
