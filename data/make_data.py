import os
import numpy as np
import torch
from pyquaternion import Quaternion
import json
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = "10000000000"

from nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

#small v1.0-mini True(train) has already been generated!!!!!!!!!!!!!!!!!!


MAP = ['boston-seaport', 'singapore-hollandvillage', 'singapore-onenorth', 'singapore-queenstown']
CAMS = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
CLASS2LABEL = {
    'road_divider': 0,
    'lane_divider': 0,
    'ped_crossing': 1,
    'contours': 2,
    'others': -1
}
NUM_CLASSES = 3
IMG_ORIGIN_H = 900
IMG_ORIGIN_W = 1600

import numpy as np
import cv2


def draw_logs(city, coordinates):
    
    img = cv2.imread(os.path.join("../dataset/nuScenes_mini/maps/basemap/", f"{city}.png"), cv2.IMREAD_GRAYSCALE)  # read in grayscale mode
    #img = 255 - img
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)  # convert to color so we can draw colored points

    print("\nimg read.")
    coordinates = [(int(x), int(y)) for x, y in coordinates]
    # draw points on the image
    for i, (x, y) in enumerate(coordinates):
        # use different colors to distinguish trajectory points (color is customizable)
        color = (0, 255, 0)
        cv2.circle(img_color, (x, y), radius=40, color=color, thickness=-1)  # filled circle

    # save the image at original size
    cv2.imwrite(f"{city}_track.png", img_color)
    print("Trajectory image saved, size:", img_color.shape)

def get_scenes(version, is_train):
    # filter by scene split
    split = {
       'v1.0-trainval': {True: 'train', False: 'val'},
        'v1.0-mini': {True: 'mini_train', False: 'mini_val'},
        'v1.0-test': {False: 'test'}
    }[version][is_train]

    return create_splits_scenes()[split]

def get_samples(nusc, scenes):
    samples = [samp for samp in nusc.sample]

    # remove samples that aren't in this split
    samples = [samp for samp in samples if
                nusc.get('scene', samp['scene_token'])['name'] in scenes]

    # sort by scene, timestamp (only to make chronological viz easier)
    samples.sort(key=lambda x: (x['scene_token'], x['timestamp']))

    return samples

# train: 8 scenes, 323 samples
# val: 
version = "v1.0-test"
out_dir = os.path.join("/path/to/sd_map_nuscenes_100x200",version)
os.makedirs(out_dir, exist_ok=True)

nusc = NuScenes(version=version, dataroot="/path/to/nuScenes", verbose=True)
scenes = get_scenes(version, False)
patch_h = 30
patch_w = 60
ch = 100  # 30/0.15
cw = 200 # 60/0.15
patch_size = (patch_h, patch_w)
samples = get_samples(nusc, scenes)
print(f"\nscenes: len = {len(scenes)}, \n{scenes[0]}")
print(f"\nsamples: len = {len(samples)}, \n{samples[0]}")

bos_sea = []  
map_rec_sea = nusc.get('map','36092f0b03a857c6a3403e25b4b7aab3')
sea_img = cv2.imread("/path/to/sd_map_nuscenes/boston-seaport.png")
mask_sea = map_rec_sea['mask']

sin_one = []
map_rec_one = nusc.get('map','53992ee3023e5494b90c316c183be829')
one_img = cv2.imread("/path/to/sd_map_nuscenes/singapore-onenorth.png")
mask_one = map_rec_one['mask']

sin_hol = []
map_rec_hol = nusc.get('map','37819e65e09e5547b8a3ceaefba56bb2')
hol_img = cv2.imread("/path/to/sd_map_nuscenes/singapore-hollandvillage.png")
mask_hol = map_rec_hol['mask']

sin_que = []
map_rec_que = nusc.get('map','93406b464a165eaba6d9de76ca09f5da')
que_img = cv2.imread("/path/to/sd_map_nuscenes/singapore-queenstown.png")
mask_que = map_rec_que['mask']

print("four maps have been loaded.")


def extract_aligned_rectangle_from_image(
    img, center_row, center_col, width, height, theta_degrees, output_path
):
    """
    From the input image, centered at (center_row, center_col) and with the given
    rotation angle theta_degrees, crop a rectangular region of width x height. The
    region may be tilted in the original image, but after reverse rotation the
    output is an axis-aligned rectangular image.

    Args:
        img: input image, a numpy array read via cv2.imread(), shape (H, W, 3)
        center_row: center row index (vertical, top to bottom, 0 at the top)
        center_col: center column index (horizontal, left to right, 0 at the left)
        width: desired cropped rectangle width (after axis alignment)
        height: desired cropped rectangle height (after axis alignment)
        theta_degrees: rotation angle (in degrees), the tilt of the original
            rectangle relative to axis-aligned
        output_path: save path for the output image, e.g. 'output.png'
    """
    #(OpenCV uses degrees, not radians)
    theta = theta_degrees

    # image size
    h_img, w_img = img.shape[:2]

    # Rotation center (col, row) — note OpenCV's rotation center is (x, y) = (col, row)
    center = (center_col, center_row)

    # Step 1: build the rotation matrix to rotate the image by -theta degrees so the target rectangle becomes axis-aligned
    M = cv2.getRotationMatrix2D(center, -theta, 1.0)

    # Step 2: apply the affine transform (rotation) to the whole image
    rotated_img = cv2.warpAffine(img, M, (w_img, h_img))

    # Step 3: in the rotated image, crop a width x height rectangle centered at (center_col, center_row)
    x1 = int(center_col - width / 2)
    y1 = int(center_row - height / 2)
    x2 = int(center_col + width / 2)
    y2 = int(center_row + height / 2)

    # boundary check to avoid out-of-range indices
    if x1<0:
        print(f"\n error: x1 = {x1} < 0, output = {output_path}")
        time.sleep(50000)
    if y1<0:
        print(f"\n error: y1 = {y1} < 0, output = {output_path}")
        time.sleep(50000)
    if x2>w_img:
        print(f"\n error: x2 = {x2} > {w_img}, output = {output_path}")
        time.sleep(50000)
    if y2>h_img:
        print(f"\n error: y2 = {y2} > {h_img}, output = {output_path}")
        time.sleep(50000)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w_img, x2)
    y2 = min(h_img, y2)

    # crop the axis-aligned rectangular region
    aligned_rect = rotated_img[y1:y2, x1:x2]

    # Step 4: save the result
    cv2.imwrite(output_path, aligned_rect)
    print(f"[INFO] Saved axis-aligned rectangular image to: {output_path}")

tot = len(samples)

if os.path.exists(os.path.join(out_dir, "sd_map.json")):
    with open(os.path.join(out_dir,"sd_map.json")) as f:
        existing_data = json.load(f)
else:
    existing_data = {}

json_data = {}

for idx in range(tot): #len(samples)
    print(f"\nidx = {idx} / {tot}")
    rec = samples[idx]
    log_rec = nusc.get('log', nusc.get('scene', rec['scene_token'])['log_token'])
    city = log_rec['location']
    ego_pose = nusc.get('ego_pose', nusc.get('sample_data', rec['data']['LIDAR_TOP'])['ego_pose_token'])
    
    #vectors = vector_map.gen_vectorized_samples(location, ego_pose['translation'], ego_pose['rotation'])
    #sample_data_record = self.nusc.get('sample_data', rec['data']['LIDAR_TOP'])
    #ego_pose = self.nusc.get('ego_pose', sample_data_record['ego_pose_token'])
    car_trans = ego_pose['translation'] # vehicle position
    pos_rotation = Quaternion(ego_pose['rotation'])
    yaw, pitch, roll = pos_rotation.yaw_pitch_roll
    print(f"city = {city}, car_trans  = {car_trans}")
    yaw = yaw / np.pi * 180.0
    print(f"yaw = {yaw} degrees")
    out_name = os.path.join(out_dir, f"{ego_pose['timestamp']}_{city}_{car_trans[0]}_{car_trans[1]}_{ego_pose['token']}.png")
    json_data[ego_pose['token']] = f"{ego_pose['timestamp']}_{city}_{car_trans[0]}_{car_trans[1]}_{ego_pose['token']}.png"
    if idx % 100 == 0:
        merged_data = {**existing_data, **json_data}
        with open(os.path.join(out_dir,"sd_map.json"), "w") as f:
            json.dump(merged_data, f, indent=4, separators=(',', ': '))
        print(f"\n\nidx == {idx}, len = {len(json_data)}, JSON file generated\n\n")

    if city == "boston-seaport":
        resx, resy = mask_sea.to_pixel_coords(car_trans[0], car_trans[1]) 
        bos_sea.append((resx[0], resy[0]))
        print(f"{city} Pixel Coordinate: {resx[0],resy[0]}")
        x = 0.451739 * resx[0] + 0.000125 * resy[0] + -611.088922 
        y = -0.001233 * resx[0] + 0.453127 * resy[0] + 94.968385

        print(f"{city} SD Map: {x,y}")
        extract_aligned_rectangle_from_image(
        sea_img, y, x, cw, ch, yaw, out_name)
        
    if city == "singapore-onenorth":
        resx, resy = mask_one.to_pixel_coords(car_trans[0], car_trans[1]) 
        sin_one.append((resx[0], resy[0]))
        print(f"{city} Pixel Coordinate: {resx[0],resy[0]}")
        x = 0.330316 * resx[0] + 0.003420 * resy[0] + 135.630889
        y = -0.000011 * resx[0] + 0.337164 * resy[0] + 46.227024
        #x = 0.330316 * resx[0] + 0.003420 * resy[0] + 135.630889 
        #y = -0.000011 * resx[0] + 0.337164 * resy[0] + 46.227024
        print(f"{city} SD Map: {x,y}")
        extract_aligned_rectangle_from_image(
        one_img, y, x, cw, ch, yaw, out_name)

    if city == "singapore-queenstown":
        resx, resy = mask_que.to_pixel_coords(car_trans[0], car_trans[1]) 
        sin_que.append((resx[0], resy[0]))
        print(f"{city} Pixel Coordinate: {resx[0],resy[0]}")
        x = 0.335098 * resx[0] + 0.000698 * resy[0] + 564.022546
        y = -0.000009 * resx[0] + 0.336473 * resy[0] + 747.430005

        print(f"{city} SD Map: {x,y}")
        extract_aligned_rectangle_from_image(
        que_img, y, x, cw, ch, yaw, out_name)

    if city == "singapore-hollandvillage":
        resx, resy = mask_hol.to_pixel_coords(car_trans[0], car_trans[1]) 
        sin_hol.append((resx[0], resy[0]))
        print(f"{city} Pixel Coordinate: {resx[0],resy[0]}")
        x = 0.335532 * resx[0] + -0.001028 * resy[0] + -337.848046 
        y = -0.001680 * resx[0] + 0.336295 * resy[0] + -195.694588

        print(f"{city} SD Map: {x,y}")
        extract_aligned_rectangle_from_image(
        hol_img, y, x, cw, ch, yaw, out_name)

    print(f"res = {resx[0], resy[0]}")
    print(f"cnt = {idx+1}\n")
    
    #prior_map = self.prior_map.get_prior_map(sample_data_record['ego_pose_token'])
#draw_logs("boston-seaport", bos_sea) 
#draw_logs("singapore-onenorth", sin_one) 
#draw_logs("singapore-queenstown", sin_que) 
#draw_logs("singapore-hollandvillage", sin_hol) 

merged_data = {**existing_data, **json_data}
with open(os.path.join(out_dir,"sd_map.json"), "w") as f:
    json.dump(merged_data, f, indent=4, separators=(',', ': '))
print("final: JSON file generated")
