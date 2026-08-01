import os
import numpy as np
import time
import torch
from PIL import Image
from pyquaternion import Quaternion
from nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from torch.utils.data import Dataset
from torch.utils.data import DistributedSampler
import torch.nn.functional as F
from data.rasterize import preprocess_map
from .const import CAMS, NUM_CLASSES, IMG_ORIGIN_H, IMG_ORIGIN_W
from .vector_map import VectorizedLocalMap
from .lidar import get_lidar_data
from .image import normalize_img, img_transform
from .utils import label_onehot_encoding
from .prior_map import PriorMap
from .sd_map import SDMap
# from .const import CAMS, NUM_CLASSES, IMG_ORIGIN_H, IMG_ORIGIN_W
# from .vector_map import VectorizedLocalMap
# from .lidar import get_lidar_data
# from .image import normalize_img, img_transform
# from .utils import label_onehot_encoding
from model.voxel import pad_or_trim_to_np


class Driver2MapDataset(Dataset):
    def __init__(self, version, dataroot, prior_map_root, sd_map_root, data_conf, is_train, satellite_map_size,
                 pose_noise_translation_std=0.0, pose_noise_rotation_std=0.0, pose_noise_seed=None,
                 all_scenes=False):
        super(Driver2MapDataset, self).__init__()
        self.pose_noise_translation_std = pose_noise_translation_std
        self.pose_noise_rotation_std = pose_noise_rotation_std
        self.pose_noise_seed = pose_noise_seed
        self.all_scenes = all_scenes
        patch_h = data_conf['ybound'][1] - data_conf['ybound'][0]
        patch_w = data_conf['xbound'][1] - data_conf['xbound'][0]
        canvas_h = int(patch_h / data_conf['ybound'][2])
        canvas_w = int(patch_w / data_conf['xbound'][2])
        # is_train is indeed False here
        self.is_train = is_train
        self.data_conf = data_conf
        self.patch_size = (patch_h, patch_w)
        self.canvas_size = (canvas_h, canvas_w)
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
        #print(f"inside dataset.py: img = {satellite_map_size}\n")
        self.prior_map = PriorMap(prior_map_root, img_size=satellite_map_size)
        self.sd_map = SDMap(sd_map_root, version, img_size=satellite_map_size)
        # prior_map corresponds to satellite_map_nuscenes
        self.vector_map = VectorizedLocalMap(dataroot, patch_size=self.patch_size, canvas_size=self.canvas_size)
        # vector_map is the vectorized map
        self.scenes = self.get_scenes(version, is_train)
        if self.all_scenes:
            self.scenes = [scene['name'] for scene in self.nusc.scene]
        self.samples = self.get_samples()
        #print(f"\nscenes: len = {len(self.scenes)}, \n{self.scenes}")
        #print(f"\nsamples: len = {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def get_scenes(self, version, is_train):
        # filter by scene split
        split = {
            'v1.0-trainval': {True: 'train', False: 'val'},
            'v1.0-mini': {True: 'mini_train', False: 'mini_val'},
            'v1.0-test': {False: 'test'}   # is_train=False means sampling over the whole val set
        }[version][is_train]

        return create_splits_scenes()[split]

    def get_samples(self):
        samples = [samp for samp in self.nusc.sample]

        # remove samples that aren't in this split
        samples = [samp for samp in samples if
                   self.nusc.get('scene', samp['scene_token'])['name'] in self.scenes]

        # sort by scene, timestamp (only to make chronological viz easier)
        samples.sort(key=lambda x: (x['scene_token'], x['timestamp']))

        return samples

    def get_lidar(self, rec):
        lidar_data = get_lidar_data(self.nusc, rec, nsweeps=3, min_distance=2.2)
        lidar_data = lidar_data.transpose(1, 0)
        num_points = lidar_data.shape[0]
        lidar_data = pad_or_trim_to_np(lidar_data, [81920, 5]).astype('float32')
        lidar_mask = np.ones(81920).astype('float32')
        lidar_mask[num_points:] *= 0.0
        return lidar_data, lidar_mask

    def perturb_maps(self, prior_map, sd_map, idx):
        if self.pose_noise_translation_std == 0.0 and self.pose_noise_rotation_std == 0.0:
            return prior_map, sd_map

        if self.pose_noise_seed is None:
            translation_noise = torch.randn(2) * self.pose_noise_translation_std
            rotation_noise = torch.randn(1).item() * self.pose_noise_rotation_std
        else:
            generator = torch.Generator()
            generator.manual_seed(self.pose_noise_seed + idx)
            translation_noise = torch.randn(2, generator=generator) * self.pose_noise_translation_std
            rotation_noise = torch.randn(1, generator=generator).item() * self.pose_noise_rotation_std

        _, height, width = prior_map.shape
        angle = torch.tensor(rotation_noise * np.pi / 180.0, dtype=prior_map.dtype)
        cos_angle = torch.cos(angle)
        sin_angle = torch.sin(angle)
        translation_x = translation_noise[0] / (width * self.data_conf['xbound'][2]) * 2.0
        translation_y = translation_noise[1] / (height * self.data_conf['ybound'][2]) * 2.0
        theta = prior_map.new_tensor([
            [cos_angle, -sin_angle, translation_x],
            [sin_angle, cos_angle, translation_y],
        ]).unsqueeze(0)
        grid = F.affine_grid(theta, prior_map.unsqueeze(0).size(), align_corners=False)
        prior_map = F.grid_sample(prior_map.unsqueeze(0), grid, mode='bilinear', padding_mode='zeros', align_corners=False).squeeze(0)
        grid = F.affine_grid(theta, sd_map.unsqueeze(0).size(), align_corners=False)
        sd_map = F.grid_sample(sd_map.unsqueeze(0), grid, mode='bilinear', padding_mode='zeros', align_corners=False).squeeze(0)
        return prior_map, sd_map

    def get_ego_pose(self, rec, idx):
        sample_data_record = self.nusc.get('sample_data', rec['data']['LIDAR_TOP'])
        ego_pose = self.nusc.get('ego_pose', sample_data_record['ego_pose_token'])
        car_trans = ego_pose['translation'] # vehicle position
        prior_map = self.prior_map.get_prior_map(sample_data_record['ego_pose_token'])
        sd_map = self.sd_map.get_sd_map(sample_data_record['ego_pose_token'])
        prior_map, sd_map = self.perturb_maps(prior_map, sd_map, idx)
        
        # Here we can obtain the corresponding sd map prior from ego_pose
        pos_rotation = Quaternion(ego_pose['rotation'])
        yaw_pitch_roll = pos_rotation.yaw_pitch_roll
        return torch.tensor(car_trans), torch.tensor(yaw_pitch_roll), prior_map, sd_map
    

    def sample_augmentation(self):
        fH, fW = self.data_conf['image_size']
        resize = (fW / IMG_ORIGIN_W, fH / IMG_ORIGIN_H)
        resize_dims = (fW, fH)
        return resize, resize_dims

    def get_imgs(self, rec): # trans is the camera position, the translation vector relative to the ego vehicle
        imgs = []
        trans = []
        rots = []
        intrins = []
        post_trans = []
        post_rots = []

        for cam in CAMS:
            samp = self.nusc.get('sample_data', rec['data'][cam])
            imgname = os.path.join(self.nusc.dataroot, samp['filename'])
            img = Image.open(imgname)

            resize, resize_dims = self.sample_augmentation()
            img, post_rot, post_tran = img_transform(img, resize, resize_dims)
            # resize, resize_dims, crop, flip, rotate = self.sample_augmentation()
            # img, post_rot, post_tran = img_transform(img, resize, resize_dims, crop, flip, rotate)

            img = normalize_img(img)
            post_trans.append(post_tran)
            post_rots.append(post_rot)
            imgs.append(img)
            sens = self.nusc.get('calibrated_sensor', samp['calibrated_sensor_token'])
            trans.append(torch.Tensor(sens['translation']))
            rots.append(torch.Tensor(Quaternion(sens['rotation']).rotation_matrix))
            intrins.append(torch.Tensor(sens['camera_intrinsic']))

        return torch.stack(imgs), torch.stack(trans), torch.stack(rots), torch.stack(intrins), torch.stack(post_trans), torch.stack(post_rots)

    def get_vectors(self, rec):
        location = self.nusc.get('log', self.nusc.get('scene', rec['scene_token'])['log_token'])['location']
        ego_pose = self.nusc.get('ego_pose', self.nusc.get('sample_data', rec['data']['LIDAR_TOP'])['ego_pose_token'])
        vectors = self.vector_map.gen_vectorized_samples(location, ego_pose['translation'], ego_pose['rotation'])
        return vectors

    def __getitem__(self, idx):
        rec = self.samples[idx]
        imgs, trans, rots, intrins, post_trans, post_rots = self.get_imgs(rec)
        lidar_data, lidar_mask = self.get_lidar(rec)
        car_trans, yaw_pitch_roll, prior_map, sd_map = self.get_ego_pose(rec, idx)
        vectors = self.get_vectors(rec)
        return imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, vectors, prior_map, sd_map

class Driver2MapSemanticDataset(Driver2MapDataset):
    def __init__(self, version, dataroot, prior_map_root, sd_map_root, data_conf, is_train, satellite_map_size,
                 pose_noise_translation_std=0.0, pose_noise_rotation_std=0.0, pose_noise_seed=None):
        super(Driver2MapSemanticDataset, self).__init__(
            version, dataroot, prior_map_root, sd_map_root, data_conf, is_train, satellite_map_size,
            pose_noise_translation_std=pose_noise_translation_std,
            pose_noise_rotation_std=pose_noise_rotation_std,
            pose_noise_seed=pose_noise_seed)
        self.thickness = data_conf['thickness']
        self.angle_class = data_conf['angle_class'] # for direction prediction, divide 360° into angle_class classes

    def get_semantic_map(self, rec):
        vectors = self.get_vectors(rec) # vectors are the vectorized map
        instance_masks, forward_masks, backward_masks = preprocess_map(vectors, self.patch_size, self.canvas_size, NUM_CLASSES, self.thickness, self.angle_class)
        semantic_masks = instance_masks != 0  # instance_mask is the instance segmentation mask; 0 means background
        semantic_masks = torch.cat([(~torch.any(semantic_masks, axis=0)).unsqueeze(0), semantic_masks])
        instance_masks = instance_masks.sum(0)
        forward_oh_masks = label_onehot_encoding(forward_masks, self.angle_class+1)
        backward_oh_masks = label_onehot_encoding(backward_masks, self.angle_class+1)
        direction_masks = forward_oh_masks + backward_oh_masks
        direction_masks = direction_masks / direction_masks.sum(0)
        return semantic_masks, instance_masks, forward_masks, backward_masks, direction_masks

    def __getitem__(self, idx):
        rec = self.samples[idx]
        imgs, trans, rots, intrins, post_trans, post_rots = self.get_imgs(rec)
        lidar_data, lidar_mask = self.get_lidar(rec)
        car_trans, yaw_pitch_roll, prior_map, sd_map = self.get_ego_pose(rec, idx)
        semantic_masks, instance_masks, _, _, direction_masks = self.get_semantic_map(rec)
        # semantic_masks is the ground truth (HD Map)
        return imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, semantic_masks, instance_masks, direction_masks, prior_map, sd_map

def semantic_dataset(version, dataroot, prior_map_root, sd_map_root, data_conf, bsz, nworkers, multi_gpu,
                     satellite_map_size, pose_noise_translation_std=0.0, pose_noise_rotation_std=0.0,
                     pose_noise_seed=None):
    #print("nusc train dataset: ")
    train_dataset = Driver2MapSemanticDataset(version, dataroot, prior_map_root, sd_map_root, data_conf, is_train=True,
                                              satellite_map_size=satellite_map_size)
    #print("nusc val dataset: ")
    val_dataset = Driver2MapSemanticDataset(
        version, dataroot, prior_map_root, sd_map_root, data_conf, is_train=False,
        satellite_map_size=satellite_map_size,
        pose_noise_translation_std=pose_noise_translation_std,
        pose_noise_rotation_std=pose_noise_rotation_std,
        pose_noise_seed=pose_noise_seed)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=bsz, shuffle=False, num_workers=nworkers)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=bsz, shuffle=True, num_workers=nworkers, drop_last=True)
    return train_loader, val_loader  # val_loader samples over the whole val set
    
    
def semantic_dataset_dist(version, dataroot, prior_map_root, sd_map_root, data_conf, bsz, nworkers, multi_gpu,satellite_map_size):
    train_dataset = Driver2MapSemanticDataset(version, dataroot, prior_map_root, sd_map_root, data_conf, is_train=True, satellite_map_size=satellite_map_size)
    val_dataset = Driver2MapSemanticDataset(version, dataroot, prior_map_root, sd_map_root, data_conf, is_train=False,satellite_map_size=satellite_map_size)

    train_sampler = DistributedSampler(train_dataset)
    val_sampler = DistributedSampler(val_dataset)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=bsz, shuffle=False, num_workers=nworkers,
                                                   drop_last=True, sampler=train_sampler, timeout=60)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=bsz, shuffle=False, num_workers=nworkers,
                                                   drop_last=True, sampler=val_sampler, timeout=60)
    return train_loader, val_loader, train_sampler, val_sampler


def semantic_dataset_test(version, dataroot, prior_map_root, sd_map_root, data_conf, bsz, nworkers):
    test_dataset = Driver2MapSemanticDataset(version, dataroot, prior_map_root, sd_map_root, data_conf, is_train=False, satellite_map_size=(400, 200))
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=bsz, shuffle=False, num_workers=nworkers)
    return test_loader


if __name__ == '__main__':
    data_conf = {
        'image_size': (900, 1600),
        'xbound': [-30.0, 30.0, 0.15],
        'ybound': [-15.0, 15.0, 0.15],
        'thickness': 5,
        'angle_class': 36,
    }

    dataset = Driver2MapSemanticDataset(version='v1.0-mini', dataroot='./dataset/nuScenes_mini/v1.0-mini', prior_map_root='./satmap/prior_map_mini', data_conf=data_conf, is_train=False)
    for idx in range(1):
    # for idx in range(dataset.__len__()):
        imgs, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, semantic_masks, instance_masks, direction_mask, prior_map = dataset.__getitem__(idx)
        # print(prior_map.shape)

