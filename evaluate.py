'''
usage alike:
CUDA_VISIBLE_DEVICES=7 python evaluate.py --modelf /path/to/driver2map/new6/model32.pt --instance_seg --direction_pred --fusion_mode seg-masked-atten --align_fusion --dataroot ./dataset/ --version v1.0-trainval --hdmap_finetune

######## Remember to modify alpha, beta values and the output message


CUDA_VISIBLE_DEVICES=7 python evaluate.py --modelf /path/to/driver2map/new6/model43.pt --instance_seg 
conda activate driver2map_v2

CUDA_VISIBLE_DEVICES=6 python evaluate.py \
  --modelf driver2map-fullparameter.pt \
  --instance_seg \
  --direction_pred \
  --fusion_mode seg-masked-atten \
  --align_fusion \
  --pose_noise_translation_std 0.0 \
  --pose_noise_rotation_std 6 \
  --pose_noise_seed 2026 \
  --dataroot ./dataset \
  --prior_map_root ./satmap/prior_map_trainval \
  --sd_map_root ./sdmap \
  --version v1.0-trainval \
  --hdmap_finetune \
  --bsz 2 \
  --nworkers 4 \
  2>&1 | tee iou_translation_6deg.log

#--no_use_fine_align
'''



import argparse
import tqdm
import torch

from data.dataset import semantic_dataset
from data.const import NUM_CLASSES
from model import get_model

from evaluation.chamfer_distance import semantic_mask_chamfer_dist_cum
from evaluation.AP import instance_mask_AP
from evaluation.iou import get_batch_iou
from postprocess.vectorize import vectorize

def onehot_encoding(logits, dim=1):
    max_idx = torch.argmax(logits, dim, keepdim=True)
    one_hot = logits.new_full(logits.shape, 0)
    one_hot.scatter_(dim, max_idx, 1)
    return one_hot


def eval_iou(model, val_loader, args):
    model.eval()
    
    total_intersect = 0
    total_union = 0
    
    with torch.no_grad():
        for cnt, (imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, semantic_gt, instance_gt, direction_gt, prior_map, sd_map) in enumerate(tqdm.tqdm(val_loader)):

            semantic, embedding, direction = model(imgs.cuda(), trans.cuda(), rots.cuda(), intrins.cuda(),
                                                post_trans.cuda(), post_rots.cuda(), lidar_data.cuda(),
                                                lidar_mask.cuda(), car_trans.cuda(), yaw_pitch_roll.cuda(),
                                                prior_map.cuda(), sd_map.cuda())
            #semantic = Bx4x200x400
            semantic_gt = semantic_gt.cuda().float()
            intersects, union = get_batch_iou(onehot_encoding(semantic), semantic_gt)
            #print(f"cnt = {cnt}, i = {intersects[1:]}, u = {union[1:]}, iou = {intersects[1:]/(union[1:]+1e-7)}")
            total_intersect += intersects
            total_union += union
    
    return total_intersect / (total_union + 1e-7)


def main(args):
    print("=" * 50)
    print("Received arguments:")
    print(f"All args: {vars(args)}")
    print("=" * 50)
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

    train_loader, val_loader = semantic_dataset(
        args.version, args.dataroot, args.prior_map_root, args.sd_map_root,
        data_conf, args.bsz, args.nworkers, args.multi_gpu, (args.satellite_img_w, args.satellite_img_h),
        pose_noise_translation_std=args.pose_noise_translation_std,
        pose_noise_rotation_std=args.pose_noise_rotation_std,
        pose_noise_seed=args.pose_noise_seed)
    print("dataset loaded.")
    model = get_model(args.model, data_conf, args, args.instance_seg, args.embedding_dim, args.direction_pred, args.angle_class)
    model.load_state_dict(torch.load(args.modelf), strict=False)
    model.cuda()
    if args.multi_gpu:
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
            
    total_params = 0
    total_size_mb = 0
    print("=== Parameter statistics===")
    print(f"Number of parameter tensors: {len(state_dict)}")
    for name, param in state_dict.items():
        # Compute parameter count
        num_params = param.numel()
        total_params += num_params
        # Compute parameter size (MB)
        param_size_mb = param.element_size() * num_params / (1024 * 1024)
        total_size_mb += param_size_mb
            
    print(f"Total parameters: {total_params:,}")
    print(f"Total size: {total_size_mb:.2f}MB")
    print(f"Expected file size: ~{total_size_mb:.2f}MB")
    #######################################

    print("\n\n\n alpha = 1, beta = 2\n\n\n")


    ############################################3

    print(eval_iou(model, val_loader, args)[1:])  # filter the background class
                                                  # filter the background class


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # multi_gpu config
    parser.add_argument("--multi_gpu", action='store_true')
    parser.add_argument("--local_rank", type=int, default=0)

    parser.add_argument("--fusion_mode", type=str, default='seg-masked-atten', choices=['seg-masked-atten'])
    parser.add_argument('--align_fusion', action='store_true')
    parser.add_argument('--pose_noise_translation_std', type=float, default=0.0,
                        help='Translation noise std in meters applied to both map inputs.')
    parser.add_argument('--pose_noise_rotation_std', type=float, default=0.0,
                        help='Rotation noise std in degrees applied to both map inputs.')
    parser.add_argument('--pose_noise_seed', type=int, default=0,
                        help='Random seed for reproducible map perturbations.')
    parser.add_argument('--use_fine_align', dest='use_fine_align', action='store_true')
    parser.add_argument('--no_use_fine_align', dest='use_fine_align', action='store_false')
    parser.set_defaults(use_fine_align=True)
    '''
    python vis_label.py ./dataset/nuScenes \
    --version v1.0-mini \
    --timestamp_prefix 1542
    CUDA_VISIBLE_DEVICES=1 python vis_pred.py \
    --modelf ./driver2map-fullparameter.pt \
    --instance_seg \
    --direction_pred \
    --map_prior \
    --hdmap_finetune \
    --align_fusion \
    --dataroot ./dataset/nuScenes \
    --prior_map_root ./satmap/prior_map_mini \
    --sd_map_root ./sdmap/ \
    --version v1.0-mini \
    --timestamp_prefix 1542
    '''


    # logging config
    #parser.add_argument("--logdir", type=str, default='./path/to/driver2map')
    # nuScenes config
    parser.add_argument('--dataroot', type=str, default='dataset/nuScenes/')
    parser.add_argument('--prior_map_root', type=str, default='./satmap/prior_map_trainval')
    parser.add_argument('--sd_map_root', type=str, default='./sdmap')
    parser.add_argument('--version', type=str, default='v1.0-trainval', choices=['v1.0-trainval', 'v1.0-mini'])

    # model config
    parser.add_argument("--hdmap_finetune", action = "store_true")
    parser.add_argument("--model", type=str, default='Driver2Map_cam')

    # training config
    parser.add_argument("--bsz", type=int, default=2)
    parser.add_argument("--nworkers", type=int, default=4)
    #parser.add_argument("--lr", type=float, default=1e-3)
    #parser.add_argument("--weight_decay", type=float, default=1e-7)

    # finetune config
    parser.add_argument('--finetune', action='store_true')
    parser.add_argument('--modelf', type=str, default=None)

    # data config
    parser.add_argument("--max_channel", type=int, default=3)
    parser.add_argument('--CD_threshold', type=int, default=5)
    parser.add_argument("--thickness", type=int, default=5)
    parser.add_argument("--image_size", nargs=2, type=int, default=[128, 352])
    parser.add_argument("--xbound", nargs=3, type=float, default=[-30.0, 30.0, 0.15])
    parser.add_argument("--ybound", nargs=3, type=float, default=[-15.0, 15.0, 0.15])
    #parser.add_argument("--xbound", nargs=3, type=float, default=[-60.0, 60.0, 0.3])
    #parser.add_argument("--ybound", nargs=3, type=float, default=[-30.0, 30.0, 0.3])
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

    # loss config
    parser.add_argument("--scale_seg", type=float, default=1.0)
    parser.add_argument("--scale_var", type=float, default=1.0)
    parser.add_argument("--scale_dist", type=float, default=1.0)
    parser.add_argument("--scale_direction", type=float, default=0.2)

    parser.add_argument('--satellite_img_h', type=int, default=200)
    parser.add_argument('--satellite_img_w', type=int, default=400)

    args = parser.parse_args()
    main(args)
