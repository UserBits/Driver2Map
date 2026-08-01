import json
import numpy as np

import torch

from data.dataset import Driver2MapDataset
from data.rasterize import rasterize_map
from data.const import NUM_CLASSES
from nuscenes.utils.splits import create_splits_scenes


class Driver2MapEvalDataset(Driver2MapDataset): # patch_size inherits from Driver2MapDataset (30, 60)
    def __init__(self, version, dataroot, eval_set, result_path, data_conf, prior_map_root = "./satmap/prior_map_trainval/", 
                 sd_map_root = "./sdmap/", max_line_count=300):
        self.eval_set = eval_set
        super(Driver2MapEvalDataset, self).__init__(version, dataroot, prior_map_root, sd_map_root, data_conf, is_train=False, satellite_map_size = [400,200])
        with open(result_path, 'r') as f:
            self.prediction = json.load(f)
        self.max_line_count = max_line_count # max_line_count uses the default value 300 at call site
        self.thickness = data_conf['thickness']

    def get_scenes(self, version, is_train):
        return create_splits_scenes()[self.eval_set]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec = self.samples[idx]
        location = self.nusc.get('log', self.nusc.get('scene', rec['scene_token'])['log_token'])['location']
        ego_pose = self.nusc.get('ego_pose', self.nusc.get('sample_data', rec['data']['LIDAR_TOP'])['ego_pose_token'])
        gt_vectors = self.vector_map.gen_vectorized_samples(location, ego_pose['translation'], ego_pose['rotation'])

        gt_map, _ = rasterize_map(gt_vectors, self.patch_size, self.canvas_size, NUM_CLASSES, self.thickness)
        if self.prediction['meta']['vector']:
            pred_vectors = self.prediction['results'][rec['token']]
            #pred_map: (num_classes, canvas_size[0], canvas_size[1]), equivalent to (batch_size, 200, 400)
            #confidence_level = a list with length equal to the total number of lines, at most 300; the first element is always -1
            # [-1, 0.8650913834571838, 0.8581845164299011, 0.9309366345405579, 0.8426867127418518, 0.8455107808113098]
            pred_map, confidence_level = rasterize_map(pred_vectors, self.patch_size, self.canvas_size, NUM_CLASSES, self.thickness)
            #print(f"in dataset.py: pred_map = {pred_map.shape}, confidence_level = {len(confidence_level)}")
            #print(type(confidence_level), confidence_level)
        else:
            pred_map = np.array(self.prediction['results'][rec['token']]['map'])
            confidence_level = self.prediction['results'][rec['token']]['confidence_level']

        confidence_level = torch.tensor(confidence_level + [-1] * (self.max_line_count - len(confidence_level)))

        return pred_map, confidence_level, gt_map
