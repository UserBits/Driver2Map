'''

usage alike:

CUDA_VISIBLE_DEVICES=4 python vis_pred.py --modelf /path/to/driver2map/new7/model43.pt --instance_seg --direction_pred --map_prior --hdmap_finetune --align_fusion

CUDA_VISIBLE_DEVICES=1 python vis_pred.py --modelf /path/to/driver2map/model27.pt --instance_seg --direction_pred --map_prior --align_fusion


'''
#params count:
# 1549 1235 1004

import argparse
import numpy as np
from PIL import Image
import os

import matplotlib.pyplot as plt

import tqdm
import torch

from data.dataset import Driver2MapDataset, CAMS
from data.const import NUM_CLASSES
from data.lidar import get_lidar_data
from model import get_model
from postprocess.vectorize import vectorize

import warnings
warnings.filterwarnings("ignore")

def onehot_encoding(logits, dim=1):
    max_idx = torch.argmax(logits, dim, keepdim=True)
    one_hot = logits.new_full(logits.shape, 0)
    one_hot.scatter_(dim, max_idx, 1)
    return one_hot


def vis_segmentation(model, val_loader):
    model.eval()
    
    output_dir = "./dataset/nuScenes_mini/vis_pred_segmentation"
    os.makedirs(output_dir, exist_ok=True)
    with torch.no_grad():
        first_batch = next(iter(val_loader))
        print("[DEBUG] first_batch type:", type(first_batch))
        print("[DEBUG] first_batch length (element count):", len(first_batch))
        print("[DEBUG] first_batch content (type and shape of each element):")
        for i, item in enumerate(first_batch):
            print(f"  Element {i}: Type = {type(item)}, Shape = {getattr(item, 'shape', 'N/A')}")
        for batchi, (imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, semantic_gt, instance_gt, direction_gt, prior_map, sd_map, timestamp) in enumerate(val_loader):

            semantic, embedding, direction = model(imgs.cuda(), trans.cuda(), rots.cuda(), intrins.cuda(),
                                                post_trans.cuda(), post_rots.cuda(), lidar_data.cuda(),
                                                lidar_mask.cuda(), car_trans.cuda(), yaw_pitch_roll.cuda(),
                                                prior_map.cuda(), sd_map.cuda(), use_sd_map=False)
            semantic = semantic.softmax(1).cpu().numpy()
            semantic[semantic_gt < 0.1] = np.nan

            for si in range(semantic.shape[0]):
                plt.figure(figsize=(4, 2))
                plt.imshow(semantic[si][1], vmin=0, cmap='Blues', vmax=1, alpha=0.6)
                plt.imshow(semantic[si][2], vmin=0, cmap='Reds', vmax=1, alpha=0.6)
                plt.imshow(semantic[si][3], vmin=0, cmap='Greens', vmax=1, alpha=0.6)

                plt.xlim(0, 400)
                plt.ylim(0, 200)
                plt.axis('off')
                plt.grid(False)

                imname = os.path.join(output_dir, f"{timestamp.item()}.jpg")
                print('saving', imname)
                plt.savefig(imname)
                plt.close()

def vis_vector(model, dataset, angle_class, timestamp_prefix):
    model.eval()
    car_img = Image.open('icon/car.png')
    
    output_dir = os.path.join(dataset.nusc.dataroot, f"vis_pred_timestamp_{timestamp_prefix}")
    os.makedirs(output_dir, exist_ok=True)

    
    with torch.no_grad():
        first_batch = dataset.nusc.sample[0]
        print("[DEBUG] first_batch type:", type(first_batch))
        print("[DEBUG] first_batch length (element count):", len(first_batch))
        print("[DEBUG] first_batch content (type and shape of each element):")
        #print({first_batch})
        for i, item in enumerate(first_batch):
            print(f"  Element {i}: Type = {type(item)}, {(item)}")
        
        selected_samples = []
        for idx, rec in enumerate(dataset.samples):
            if str(rec['timestamp']).startswith(timestamp_prefix):
                selected_samples.append((idx, rec, rec['timestamp']))

        for idx, rec, timestamp in tqdm.tqdm(selected_samples):
            imgs, trans, rots, intrins, post_trans, post_rots = dataset.get_imgs(rec)
            lidar_data, lidar_mask = dataset.get_lidar(rec)
            car_trans, yaw_pitch_roll, prior_map, sd_map = dataset.get_ego_pose(rec, idx)
            vectors = dataset.get_vectors(rec)
            '''
            lidar_top_path = dataset.nusc.get_sample_data_path(rec['data']['LIDAR_TOP'])
            base_path = lidar_top_path.split('/')[-1].replace('__LIDAR_TOP__', '_').split('.')[0]
            base_path = os.path.join(output_dir, base_path)

            if not os.path.exists(base_path):
                os.mkdir(base_path)
            
            print(f"imgs: {type(imgs), imgs.shape}")
            print(f"trans: {type(trans), trans.shape}")
            print(f"rots: {type(rots), rots.shape}")
            print(f"intrins: {type(intrins), intrins.shape}")
            print(f"post_trans: {type(post_trans), post_trans.shape}")
            print(f"post_rots: {type(post_rots), post_rots.shape}")
            print(f"lidar_data: {type(lidar_data), lidar_data.shape}")
            print(f"lidar_mask: {type(lidar_mask), lidar_mask.shape}")
            print(f"car_trans: {type(car_trans), car_trans.shape}")
            print(f"yaw_pitch_roll: {type(yaw_pitch_roll), yaw_pitch_roll.shape}")
            print(f"prior_map: {type(prior_map), prior_map.shape}")
            print(f"sd_map: {type(sd_map), sd_map.shape}")'''

            lidar_data = torch.tensor(lidar_data)
            lidar_mask = torch.tensor(lidar_mask)

            segmentation, embedding, direction = model(
                                                    imgs.unsqueeze(0).cuda(), 
                                                    trans.unsqueeze(0).cuda(), 
                                                    rots.unsqueeze(0).cuda(), 
                                                    intrins.unsqueeze(0).cuda(),
                                                    post_trans.unsqueeze(0).cuda(), 
                                                    post_rots.unsqueeze(0).cuda(), 
                                                    lidar_data.unsqueeze(0).cuda(),
                                                    lidar_mask.unsqueeze(0).cuda(), 
                                                    car_trans.unsqueeze(0).cuda(), 
                                                    yaw_pitch_roll.unsqueeze(0).cuda(),
                                                    prior_map.unsqueeze(0).cuda(), 
                                                    sd_map.unsqueeze(0).cuda(),
                                                    use_sd_map = False)

            for si in range(segmentation.shape[0]):
                coords, _, _ = vectorize(segmentation[si], embedding[si], direction[si], angle_class)

                for coord in coords:
                    # === modification start: add line smoothing ===
                    if len(coord) >= 3:  # smooth only when there are enough points
                        from scipy.interpolate import splprep, splev
                        try:
                            # B-spline interpolation smoothing
                            tck, u = splprep([coord[:, 0], coord[:, 1]], s=0)
                            u_new = np.linspace(0, 1, len(coord) * 3)  # triple the point density
                            x_new, y_new = splev(u_new, tck)
                            plt.plot(x_new, y_new, linewidth=5, solid_capstyle='round')
                        except:
                            # if interpolation fails, fall back to the original polyline
                            plt.plot(coord[:, 0], coord[:, 1], linewidth=5)
                    else:
                        # when there are too few points, plot the polyline directly
                        plt.plot(coord[:, 0], coord[:, 1], linewidth=5)
                    # === modification end ===

                plt.xlim((0, segmentation.shape[3]))
                plt.ylim((0, segmentation.shape[2]))
                plt.axis('off')
                plt.grid(False)
                plt.imshow(car_img, extent=[segmentation.shape[3]//2-15, segmentation.shape[3]//2+15, segmentation.shape[2]//2-12, segmentation.shape[2]//2+12])

                img_name = os.path.join(output_dir, f'{timestamp}.jpg')
                print('saving', img_name)
                plt.savefig(img_name)
                plt.close()
    #function ended.
    

'''def vis_vector(model, val_loader, angle_class):
    model.eval()
    car_img = Image.open('icon/car.png')
    
    output_dir = "./dataset/nuScenes_mini/vis_pred"
    os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad():
        first_batch = next(iter(val_loader))
        print("[DEBUG] first_batch type:", type(first_batch))
        print("[DEBUG] first_batch length (element count):", len(first_batch))
        print("[DEBUG] first_batch content (type and shape of each element):")
        for i, item in enumerate(first_batch):
            print(f"  Element {i}: Type = {type(item)}, Shape = {getattr(item, 'shape', 'N/A')}")
        for batchi, (imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, semantic_gt, instance_gt, direction_gt, prior_map, sd_map, timestamp) in enumerate(val_loader):

            segmentation, embedding, direction = model(imgs.cuda(), trans.cuda(), rots.cuda(), intrins.cuda(),
                                                       post_trans.cuda(), post_rots.cuda(), lidar_data.cuda(),
                                                       lidar_mask.cuda(), car_trans.cuda(), yaw_pitch_roll.cuda(),
                                                       prior_map.cuda(), sd_map.cuda())

            for si in range(segmentation.shape[0]):
                coords, _, _ = vectorize(segmentation[si], embedding[si], direction[si], angle_class)

                for coord in coords:
                    plt.plot(coord[:, 0], coord[:, 1], linewidth=5)

                plt.xlim((0, segmentation.shape[3]))
                plt.ylim((0, segmentation.shape[2]))
                plt.axis('off')
                plt.grid(False)
                plt.imshow(car_img, extent=[segmentation.shape[3]//2-15, segmentation.shape[3]//2+15, segmentation.shape[2]//2-12, segmentation.shape[2]//2+12])

                img_name = os.path.join(output_dir, f'{timestamp.item()}.jpg')
                print('saving', img_name)
                plt.savefig(img_name)
                plt.close()'''


def main(args):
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

    #train_loader, val_loader = semantic_dataset(args.version, args.dataroot, 
    #        args.prior_map_root, args.sd_map_root, data_conf, args.bsz, args.nworkers, 
    #        args.multi_gpu, (args.satellite_img_w, args.satellite_img_h))
    dataset = Driver2MapDataset(version=args.version, dataroot=args.dataroot, data_conf=data_conf, is_train=False,
    prior_map_root=args.prior_map_root, sd_map_root=args.sd_map_root,
    satellite_map_size=[args.satellite_img_w, args.satellite_img_h], all_scenes=True)
    
    
    model = get_model(args.model, data_conf, args, args.instance_seg, 
            args.embedding_dim, args.direction_pred, angle_class = args.angle_class,
            use_sd_map = False)
    total_params = sum(1 for p in model.state_dict().values())

    print(f"\n\nModel total registered parameters: {total_params:,}\n\n")
    #model = get_model(args.model, data_conf, args.instance_seg, args.embedding_dim, args.direction_pred, args.angle_class)

    state_dict = torch.load(args.modelf)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    # === added: inspect parameter loading ===
    loaded_keys = [k for k in state_dict.keys() if k not in missing_keys and k not in unexpected_keys]

    print(f"[INFO] Successfully loaded parameters ({len(loaded_keys)}):")
    for k in loaded_keys[:5]:  # print only the first 5 examples
        print(f"  - {k}")
    if len(loaded_keys) > 5:
        print(f"  ... and {len(loaded_keys)-5} more.")

    if missing_keys:
        print(f"[WARN] Missing parameters ({len(missing_keys)}):")
        for k in missing_keys:
            print(f"  - {k}")

    if unexpected_keys:
        print(f"[WARN] Unexpected parameters ({len(unexpected_keys)}):")
        for k in unexpected_keys:
            print(f"  - {k}")
    # ==============================

    model.cuda()
    vis_vector(model, dataset, args.angle_class, args.timestamp_prefix)
    #vis_segmentation(model, val_loader)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # logging config
    parser.add_argument("--logdir", type=str, default='/path/to/driver2map/new7/model43.pt')

    # nuScenes config
    parser.add_argument('--dataroot', type=str, default='dataset/nuScenes_mini/')
    parser.add_argument('--prior_map_root', type=str, default='./satmap/prior_map_mini')
    parser.add_argument('--version', type=str, default='v1.0-mini', choices=['v1.0-trainval', 'v1.0-mini'])
    parser.add_argument('--sd_map_root', type=str, default='./sdmap/')
    parser.add_argument('--timestamp_prefix', type=str, default='1542')

    # model config
    parser.add_argument("--model", type=str, default='Driver2Map_cam')

    # training config
    #parser.add_argument("--nepochs", type=int, default=30)
    parser.add_argument("--max_grad_norm", type=float, default=5.0)
    parser.add_argument("--pos_weight", type=float, default=4)
    parser.add_argument("--bsz", type=int, default=1)
    parser.add_argument("--nworkers", type=int, default=2)
    #parser.add_argument("--lr", type=float, default=1e-3)
    #parser.add_argument("--weight_decay", type=float, default=1e-7)

    # finetune config
    parser.add_argument('--hdmap_finetune', action='store_true')
    parser.add_argument('--modelf', type=str, default=None)

    # data config
    parser.add_argument("--thickness", type=int, default=5)
    parser.add_argument("--image_size", nargs=2, type=int, default=[128, 352])
    parser.add_argument("--xbound", nargs=3, type=float, default=[-30.0, 30.0, 0.15])
    parser.add_argument("--ybound", nargs=3, type=float, default=[-15.0, 15.0, 0.15])
    parser.add_argument("--zbound", nargs=3, type=float, default=[-10.0, 10.0, 20.0])
    parser.add_argument("--dbound", nargs=3, type=float, default=[4.0, 45.0, 1.0])
    parser.add_argument("--fusion_mode", nargs=1, type=str, default="seg-masked-atten")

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

    # multi_gpu config
    parser.add_argument("--multi_gpu", action = "store_true")
    parser.add_argument("--local_rank", type=int, default=0)

    parser.add_argument('--align_fusion', action='store_true')
    parser.add_argument('--use_fine_align', dest='use_fine_align', action='store_true')
    parser.add_argument('--no_use_fine_align', dest='use_fine_align', action='store_false')
    parser.set_defaults(use_fine_align=True)

    # map prior config
    parser.add_argument('--map_prior', action='store_true')
    parser.add_argument('--satellite_img_h', type=int, default=200)
    parser.add_argument('--satellite_img_w', type=int, default=400)
    args = parser.parse_args()
    main(args)
