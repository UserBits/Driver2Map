'''
usage:
CUDA_VISIBLE_DEVICES=5 python export_pred_to_json.py --modelf /path/to/driver2map/new6/model43.pt --instance_seg --direction_pred --fusion_mode seg-masked-atten --align_fusion --dataroot ./dataset/ --version v1.0-trainval --output /path/to/driver2map_ablations/alpha1_beta1.json --hdmap_finetune
'''
# Remember to modify alpha, beta parameters and the output path

import argparse
import mmcv
import tqdm
import torch

from data.dataset import semantic_dataset
from data.const import NUM_CLASSES
from model import get_model
from postprocess.vectorize import vectorize
import warnings
warnings.filterwarnings("ignore")

def gen_dx_bx(xbound, ybound):
    dx = [row[2] for row in [xbound, ybound]]
    bx = [row[0] + row[2] / 2.0 for row in [xbound, ybound]]
    nx = [(row[1] - row[0]) / row[2] for row in [xbound, ybound]]
    return dx, bx, nx

def export_to_json(model, val_loader, angle_class, args):
    submission = {
        "meta": {
            "use_camera": True,
            "use_lidar": False,
            "use_radar": False,
            "use_external": False,
            "vector": True,
        },
        "results": {}
    }

    dx, bx, nx = gen_dx_bx(args.xbound, args.ybound)

    model.eval()
    with torch.no_grad():
        for batchi, (imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, 
                    yaw_pitch_roll, segmentation_gt, instance_gt, direction_gt, prior_map, sd_map) in enumerate(tqdm.tqdm(val_loader)):
            segmentation, embedding, direction = model(imgs.cuda(), trans.cuda(), rots.cuda(), intrins.cuda(),
                                                       post_trans.cuda(), post_rots.cuda(), lidar_data.cuda(),
                                                       lidar_mask.cuda(), car_trans.cuda(), yaw_pitch_roll.cuda(),
                                                       prior_map.cuda(), sd_map.cuda())

            for si in range(segmentation.shape[0]):
                coords, confidences, line_types = vectorize(segmentation[si], embedding[si], direction[si], angle_class)
                vectors = []
                for coord, confidence, line_type in zip(coords, confidences, line_types):
                    vector = {'pts': coord * dx + bx, 'pts_num': len(coord), "type": line_type, "confidence_level": confidence}
                    vectors.append(vector)
                rec = val_loader.dataset.samples[batchi * val_loader.batch_size + si]
                submission['results'][rec['token']] = vectors # output based on instance segmentation

    mmcv.dump(submission, args.output)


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

    model = get_model(args.model, data_conf, args, args.instance_seg, 
    args.embedding_dim, args.direction_pred, args.angle_class)
    model.load_state_dict(torch.load(args.modelf), strict=False)
    model.cuda()

    state_dict = model.state_dict()
            
    total_params = 0
    total_size_mb = 0
    print("=== Parameter statistics===")
    print(f"Number of parameter tensors: {len(state_dict)}")
    for name, param in state_dict.items():
        # count parameters
        num_params = param.numel()
        total_params += num_params
        # calculate parameter size (MB)
        param_size_mb = param.element_size() * num_params / (1024 * 1024)
        total_size_mb += param_size_mb
            
    print(f"Total parameters: {total_params:,}")
    print(f"Total size: {total_size_mb:.2f}MB")
    print(f"Expected file size: ~{total_size_mb:.2f}MB")
    checkpoint = torch.load(args.modelf, map_location=f'cuda:{device_id}' if args.multi_gpu else 'cuda')
    
    model_state_dict = model.state_dict()
    # get checkpoint state dict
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
            print(f"unexpected: {key}")
        
    for key in model_state_dict.keys():
        if key not in checkpoint_state_dict:
            missing_params.append(key)
      
    total_model_params = len(model_state_dict)
    total_checkpoint_params = len(checkpoint_state_dict)
        

    print("\n===================")
    print(f"checkpoint params total: {total_checkpoint_params}")
    print(f"model params total: {total_model_params}")
    print(f"loaded params count: {matched_params}")
    print(f"missing params count: {len(missing_params)}")
    print(f"unexpected params count: {len(unexpected_params)}")
            # originally: 1235, fully loaded, hdmap_finetune module not considered
            # later: total 1549, missing 314
    print("===================\n")

    train_loader, val_loader = semantic_dataset(
        args.version, args.dataroot, args.prior_map_root, args.sd_map_root,
        data_conf, args.bsz, args.nworkers, args.multi_gpu, (args.satellite_img_w, args.satellite_img_h),
        pose_noise_translation_std=args.pose_noise_translation_std,
        pose_noise_rotation_std=args.pose_noise_rotation_std,
        pose_noise_seed=args.pose_noise_seed)

    print("\n\n\nalpha = 1, beta = 2\n\n\n")
    export_to_json(model, val_loader, args.angle_class, args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument("--multi_gpu", action = 'store_true')
    parser.add_argument("--local_rank", type=int, default=0)

    parser.add_argument("--fusion_mode", type=str, default='seg-masked-atten', choices=['attention', 'swin-atten', 'deform-atten', 'masked-atten', 'seg-masked-atten'])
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
    
    parser.add_argument("--logdir", type=str, default='/path/to/driver2map/new1/model29.pt')
    
    # nuScenes config
    parser.add_argument('--dataroot', type=str, default='dataset/nuScenes_trainval/')
    parser.add_argument('--prior_map_root', type=str, default='./satmap/prior_map_trainval')
    parser.add_argument('--sd_map_root', type=str, default='./sdmap/')
    parser.add_argument('--version', type=str, default='v1.0-trainval', choices=['v1.0-trainval', 'v1.0-mini'])

    # model config
    parser.add_argument("--model", type=str, default='Driver2Map_cam')
    parser.add_argument("--hdmap_finetune", action = "store_true")
    # when --hdmap_finetune is set, enable mae_head module to fine-tune the output (10~15 epochs)

    # training config
    parser.add_argument("--bsz", type=int, default=2)  #batch_size
    parser.add_argument("--nworkers", type=int, default=4)


    parser.add_argument('--modelf', type=str, default=None)

    # data config
    parser.add_argument("--thickness", type=int, default=5)
    parser.add_argument("--image_size", nargs=2, type=int, default=[128, 352])
    parser.add_argument("--xbound", nargs=3, type=float, default=[-30.0, 30.0, 0.15])
    parser.add_argument("--ybound", nargs=3, type=float, default=[-15.0, 15.0, 0.15])
    parser.add_argument("--zbound", nargs=3, type=float, default=[-10.0, 10.0, 20.0])
    parser.add_argument("--dbound", nargs=3, type=float, default=[4.0, 45.0, 1.0])

    # output
    parser.add_argument("--output", type=str, default='nusc_trainval_pred.json')

    # logging config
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


    args = parser.parse_args()
    main(args)
