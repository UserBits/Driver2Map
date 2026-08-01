'''

This python file is to load SD Map piles.
While prior_map.py is to load Satellite map piles, not "map prior".

'''


import os.path
import json
from math import sin, cos, tan, pi
import numpy as np
import random
from PIL import Image
from torchvision import transforms
import torchvision
from nuscenes.eval.common.utils import quaternion_yaw, Quaternion
from .coordinate_trans import local2global, params


normalize_img = torchvision.transforms.Compose((
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
)) # mean and std value from ImageNet dataset


class SDMap(object): # loads the standard definition map prior (SD_Map_Prior)
    def __init__(self, sd_map_root, version, img_size):
        super().__init__()
        self.data_root = os.path.join(sd_map_root, version)
        #print(f"inside sd_map.py: img_size = {img_size}\n")
        #print(f"in sd_map.py:  data_root = {self.data_root}\n\n")
        f = open(os.path.join(self.data_root, 'sd_map.json'), 'r')
        content = f.read()
        self.config = json.loads(content)
        self.img_size = img_size

    # get SD(Standard Definition) map by sample ego_pose token
    def get_sd_map(self, token):
        img_file = self.config[token]
        #print(f"token = {token}, img_file = {img_file}")
        # values = list(self.config.values())
        # ran = random.randint(0, len(values)-1)
        # img_file = values[ran]

        img = Image.open(os.path.join(self.data_root, img_file))
        #print(img.size)
        img = img.resize(self.img_size)
        img = img.transpose(Image.FLIP_TOP_BOTTOM)   
        # Since FR and FL are mirrored, and BL and BR are mirrored, flip top-to-bottom
        img_tensor = normalize_img(img)
        #print(f"inside sd_map.py: img = {img_tensor.shape}\n") #3,200,400
        return img_tensor


if __name__ == '__main__':
    sd_map = SDMap(sd_map_root='/path/to/driver2map/sdmap/', version="v1.0-mini",img_size=(400, 200))
    for key in sd_map.config.keys():
        img = sd_map.get_sd_map(key)

