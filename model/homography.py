import numpy as np
import torch
import torch.nn as nn
import cv2
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path

CAM_FL = 0
CAM_F = 1
CAM_FR = 2
CAM_BL = 3
CAM_B = 4
CAM_BR = 5

def emergency_exit():
    """Exit and clean up GPU resources."""
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
        import gc
        gc.collect()
    
    sys.exit(0)


# =========================================================
# Projections
# =========================================================
def rotation_from_euler(rolls, pitchs, yaws, cuda=True):
    """
    Get rotation matrix
    Args:
        roll, pitch, yaw:       In degrees

    Returns:
        R:          [B, 4, 4]
    """
    B = len(rolls)

    si, sj, sk = torch.sin(rolls), torch.sin(pitchs), torch.sin(yaws)
    ci, cj, ck = torch.cos(rolls), torch.cos(pitchs), torch.cos(yaws)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk

    R = torch.eye(4).unsqueeze(0).repeat(B, 1, 1)
    if cuda:
        R = R.cuda()
    R[:, 0, 0] = cj * ck
    R[:, 0, 1] = sj * sc - cs
    R[:, 0, 2] = sj * cc + ss
    R[:, 1, 0] = cj * sk
    R[:, 1, 1] = sj * ss + cc
    R[:, 1, 2] = sj * cs - sc
    R[:, 2, 0] = -sj
    R[:, 2, 1] = cj * si
    R[:, 2, 2] = cj * ci
    return R


def perspective(cam_coords, proj_mat, h, w, extrinsic, offset=None):
    """
    P = proj_mat @ (x, y, z, 1)
    Project cam2pixel

    Args:
        cam_coords:         [B, 4, npoints]
        proj_mat:           [B, 4, 4]

    Returns:
        pix coords:         [B, h, w, 2]
    """
    eps = 1e-7
    pix_coords = proj_mat @ cam_coords

    N, _, _ = pix_coords.shape

    if extrinsic:
        pix_coords[:, 0] += offset[0] / 2
        pix_coords[:, 2] -= offset[1] / 8
        pix_coords = torch.stack([pix_coords[:, 2], pix_coords[:, 0]], axis=1)
    else:
        pix_coords = pix_coords[:, :2, :] / (pix_coords[:, 2, :][:, None, :] + eps)
    pix_coords = pix_coords.view(N, 2, h, w)
    pix_coords = pix_coords.permute(0, 2, 3, 1).contiguous()
    return pix_coords


def bilinear_sampler(imgs, pix_coords):
    """
    Construct a new image by bilinear sampling from the input image.
    Args:
        imgs:                   [B, H, W, C]
        pix_coords:             [B, h, w, 2]
    :return:
        sampled image           [B, h, w, c]
    """
    B, img_h, img_w, img_c = imgs.shape
    B, pix_h, pix_w, pix_c = pix_coords.shape
    out_shape = (B, pix_h, pix_w, img_c)

    pix_x, pix_y = torch.split(pix_coords, 1, dim=-1)  # [B, pix_h, pix_w, 1]

    # Rounding
    pix_x0 = torch.floor(pix_x)
    pix_x1 = pix_x0 + 1
    pix_y0 = torch.floor(pix_y)
    pix_y1 = pix_y0 + 1

    # Clip within image boundary
    y_max = (img_h - 1)
    x_max = (img_w - 1)

    pix_x0 = torch.clip(pix_x0, 0, x_max)
    pix_y0 = torch.clip(pix_y0, 0, y_max)
    pix_x1 = torch.clip(pix_x1, 0, x_max)
    pix_y1 = torch.clip(pix_y1, 0, y_max)

    # Weights [B, pix_h, pix_w, 1]
    wt_x0 = pix_x1 - pix_x
    wt_x1 = pix_x - pix_x0
    wt_y0 = pix_y1 - pix_y
    wt_y1 = pix_y - pix_y0

    # indices in the image to sample from
    dim = img_w

    # Apply the lower and upper bound pix coord
    base_y0 = pix_y0 * dim
    base_y1 = pix_y1 * dim

    # 4 corner vert ices
    idx00 = (pix_x0 + base_y0).view(B, -1, 1).repeat(1, 1, img_c).long()
    idx01 = (pix_x0 + base_y1).view(B, -1, 1).repeat(1, 1, img_c).long()
    idx10 = (pix_x1 + base_y0).view(B, -1, 1).repeat(1, 1, img_c).long()
    idx11 = (pix_x1 + base_y1).view(B, -1, 1).repeat(1, 1, img_c).long()

    # Gather pixels from image using vertices
    imgs_flat = imgs.reshape([B, -1, img_c])

    im00 = torch.gather(imgs_flat, 1, idx00).reshape(out_shape)
    im01 = torch.gather(imgs_flat, 1, idx01).reshape(out_shape)
    im10 = torch.gather(imgs_flat, 1, idx10).reshape(out_shape)
    im11 = torch.gather(imgs_flat, 1, idx11).reshape(out_shape)

    # Apply weights [pix_h, pix_w, 1]
    w00 = wt_x0 * wt_y0
    w01 = wt_x0 * wt_y1
    w10 = wt_x1 * wt_y0
    w11 = wt_x1 * wt_y1
    output = w00 * im00 + w01 * im01 + w10 * im10 + w11 * im11
    return output


def plane_grid(xbound, ybound, zs, yaws, rolls, pitchs, cuda=True):
    B = len(zs)

    xmin, xmax = xbound[0], xbound[1]
    num_x = int((xbound[1] - xbound[0]) / xbound[2])
    ymin, ymax = ybound[0], ybound[1]
    num_y = int((ybound[1] - ybound[0]) / ybound[2])

    # y = torch.linspace(xmin, xmax, num_x, dtype=torch.double).cuda()
    # x = torch.linspace(ymin, ymax, num_y, dtype=torch.double).cuda()
    y = torch.linspace(xmin, xmax, num_x)
    x = torch.linspace(ymin, ymax, num_y)
    if cuda:
        x = x.cuda()
        y = y.cuda()

    y, x = torch.meshgrid(x, y)

    x = x.flatten()
    y = y.flatten()

    x = x.unsqueeze(0).repeat(B, 1)
    y = y.unsqueeze(0).repeat(B, 1)

    # z = torch.ones_like(x, dtype=torch.double).cuda() * zs.view(-1, 1)
    # d = torch.ones_like(x, dtype=torch.double).cuda()
    z = torch.ones_like(x) * zs.view(-1, 1)
    d = torch.ones_like(x)
    if cuda:
        z = z.cuda()
        d = d.cuda()

    coords = torch.stack([x, y, z, d], axis=1)

    rotation_matrix = rotation_from_euler(pitchs, rolls, yaws, cuda)

    coords = rotation_matrix @ coords
    return coords


def ipm_from_parameters(image, xyz, K, RT, target_h, target_w, extrinsic, post_RT=None):
    """
    :param image: [B, H, W, C]
    :param xyz: [B, 4, npoints]
    :param K: [B, 4, 4]
    :param RT: [B, 4, 4]
    :param target_h: int
    :param target_w: int
    :return: warped_images: [B, target_h, target_w, C]
    """
    P = K @ RT
    if post_RT is not None:
        P = post_RT @ P
    P = P.reshape(-1, 4, 4)
    pixel_coords = perspective(xyz, P, target_h, target_w, extrinsic, image.shape[1:3])
    image2 = bilinear_sampler(image, pixel_coords)
    image2 = image2.type_as(image)
    return image2 #[B, H, W, C]


class PlaneEstimationModule(nn.Module):
    
    def __init__(self, N, C):
        super(PlaneEstimationModule, self).__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.linear = nn.Linear(N*C, 3)

        self.linear.weight.data.fill_(0.)
        self.linear.bias.data.fill_(0.)

    def forward(self, x):
        B, N, C, H, W = x.shape
        x = x.view(B*N, C, H, W)
        x = self.max_pool(x)
        x = x.view(B, N*C)
        x = self.linear(x)
        z, pitch, roll = x[:, 0], x[:, 1], x[:, 2]
        return z, pitch, roll


class IPM(nn.Module):
    def __init__(self, args, xbound, ybound, N, C, z_roll_pitch=False, visual=False, extrinsic=False, cuda=True):
        #self.ipm = IPM(args, ipm_xbound, ipm_ybound, N=6, C=self.camC, extrinsic=True)
        #self.CamC =64
        super(IPM, self).__init__()
        self.device_id = args.local_rank
        self.visual = visual
        self.z_roll_pitch = z_roll_pitch
        self.xbound = xbound
        self.ybound = ybound
        self.extrinsic = extrinsic
        #print(f"xbound = {xbound}") #[-60, 60, 0.6]
        #print(f"ybound = {ybound}") #[-30, 30, 0.6]
        self.w = int((xbound[1] - xbound[0]) / xbound[2])
        self.h = int((ybound[1] - ybound[0]) / ybound[2])
        # 200 x 100 pixels
        if z_roll_pitch:
            self.plane_esti = PlaneEstimationModule(N, C)
        else:
            zs = torch.tensor([0.]).cuda()
            yaws = torch.tensor([0.]).cuda()
            rolls = torch.tensor([0.]).cuda()
            pitchs = torch.tensor([0.]).cuda()
            self.planes = plane_grid(self.xbound, self.ybound, zs, yaws, rolls, pitchs)[0]

        tri_mask = np.zeros((self.h, self.w))
        vertices = np.array([[0, 0], [0, self.h], [self.w, self.h]], np.int32)
        pts = vertices.reshape((-1, 1, 2))
        cv2.fillPoly(tri_mask, [pts], color=1.)
       
        #emergency_exit()
        ####### tri_mask is a (100,200) tensor with 1 in the bottom-left and 0 in the top-right
        self.tri_mask = torch.tensor(tri_mask[None, :, :, None])
        self.flipped_tri_mask = torch.flip(self.tri_mask, [2]).bool() # flip along the F-L (front-back) direction
        if cuda:
            self.tri_mask = self.tri_mask.cuda()
            self.flipped_tri_mask = self.flipped_tri_mask.cuda()
        self.tri_mask = self.tri_mask.bool()

    def mask_warped(self, warped_fv_images):
        #print(f"tri_mask = {self.tri_mask}\n")
        warped_fv_images[:, CAM_F, :, :self.w//2, :] *= 0  # CAM_FRONT
        # the right half is non-zero, which is the front view
        warped_fv_images[:, CAM_FL] *= self.flipped_tri_mask  # CAM_FRONT_LEFT
        warped_fv_images[:, CAM_FR] *= ~self.tri_mask  # CAM_FRONT_RIGHT
        warped_fv_images[:, CAM_B, :, self.w//2:, :] *= 0  # CAM_BACK
        warped_fv_images[:, CAM_BL] *= self.tri_mask  # CAM_BACK_LEFT
        warped_fv_images[:, CAM_BR] *= ~self.flipped_tri_mask  # CAM_BACK_RIGHT
        return warped_fv_images
    
    def compute_camera_weights(self, warped_fv_images):
    
        B, N, H, W, C = warped_fv_images.shape
        device = warped_fv_images.device
        
        '''
        x>0.5W is positive, y>0.5H is positive
        '''
        # center position of each view, not the camera center
        cam_positions = {
            CAM_F: torch.tensor([40, 0], device=device),    # front camera
            CAM_FL: torch.tensor([20, 20], device=device),  # front-left camera
            CAM_FR: torch.tensor([20, -20], device=device),   # front-right camera
            CAM_B: torch.tensor([-40, 0], device=device),   # back camera
            CAM_BL: torch.tensor([-20, 20], device=device), # back-left camera
            CAM_BR: torch.tensor([-20, -20], device=device)   # back-right camera
        }
        # camera orientation in radians
        cam_orientations = {
            CAM_F: 0.0,           
            CAM_FL: 55.0,       
            CAM_FR: -55.0,     
            CAM_B: 180.0,         
            CAM_BL: 110.0,
            CAM_BR: -110.0
        }
        # camera field of view range
        cam_ranges = {
            CAM_F: 70.0,          
            CAM_FL: 70.0,      
            CAM_FR: 70.0,     
            CAM_B: 130.0,         
            CAM_BL: 70.0,    
            CAM_BR: 70.0 
        }
    
        # convert pixel coordinates to real distance
        x_scale = 120.0 / self.w  
        y_scale = 60.0 / self.h   
        xx, yy = torch.meshgrid(
            torch.arange(W, device=device),
            torch.arange(H, device=device),
            indexing='xy'
        )
        # generate x column and y row coordinate matrices
    
        # BEV coordinate system: x forward, y left
        x_coords = (xx.float() - W/2) * x_scale  
        y_coords = (yy.float() - H/2) * y_scale  
    
        weights = torch.zeros(B, N, H, W, 1, device=device)
        bev_center = torch.tensor([0, 0], device = device)
    
        for cam_idx, pos in cam_positions.items():

            orientation = cam_orientations[cam_idx]
            crange = cam_ranges[cam_idx]

            # distance weight
            dist = torch.sqrt(
                (x_coords - pos[0])**2 + 
                (y_coords - pos[1])**2
            ).unsqueeze(0).unsqueeze(-1)  # (1,H,W,1)
            distance_weight = (1.0 / (dist + 0.1)).unsqueeze(-1)
            #print(f"distance_weight = {distance_weight.shape}")

            # direction weight, based on the angle difference between the point direction and the camera view centerline
            pixel_pos = torch.stack([x_coords, y_coords], dim=-1).unsqueeze(0).unsqueeze(-1)  
                    # [1, H, W, 2, 1]
            cam_pos_expanded = bev_center.view(1, 1, 1, 2, 1).expand_as(pixel_pos)
            #print(f"pixel_pos = {pixel_pos.shape}\n")
            # camera view centerline vector
            forward_vec = torch.tensor([
                torch.cos(torch.tensor(orientation / 180.0 * np.pi)),  # x component
                torch.sin(torch.tensor(orientation / 180.0 * np.pi))   # y component
            ], device=device).view(1, 1, 1, 2, 1)
            # vector from camera to point
            #print(f"forward_vec = {forward_vec.shape}\n")
            to_pixel_vec = pixel_pos - cam_pos_expanded
        
            # direction weight
            # compute the angle difference between the point-camera line and the camera forward direction
            dot_product = torch.sum(forward_vec * to_pixel_vec, dim=-2, keepdim=True)  # [1, H, W, 1, 1]
            #print(f"dot_product = {dot_product.shape}")

            norm_forward = torch.norm(forward_vec, dim=-2, keepdim=True)  # [1, 1, 1, 1, 1]
            #print(f"norm_forward = {norm_forward.shape}")

            norm_to_pixel = torch.norm(to_pixel_vec, dim=-2, keepdim=True)  # [1, H, W, 1, 1]
            #print(f"norm_to_pixel = {norm_to_pixel.shape}")
            
            cos_angle = dot_product / (norm_forward * norm_to_pixel + 1e-8)
            angle_diff = torch.acos(torch.clamp(cos_angle, -0.9999, 0.9999))
                    # floating point error, so do not use -1.0, 1.0
            #print(f"angle_diff = {angle_diff.shape}")  # [1, H, W, 1, 1]

            # nuScenes camera field of view is roughly 70 degrees, rear camera is 130 degrees
            field_of_view = np.pi * crange / 180.0
            view_weight = torch.where(
                angle_diff <= field_of_view / 2,
                torch.clamp(torch.cos(angle_diff * 2), min=0.0),   # maximum weight at the center of the field of view
                torch.zeros_like(angle_diff)
            )
            #print(f"view_weight = {view_weight.shape}")
            alpha = 1.0   # distance weight importance
            beta = 2.0    # direction weight importance  
        
            combined_weight = (
                alpha * distance_weight +
                beta * view_weight 
            )
            #print(f"combined_weight = {combined_weight.shape}\n")
            weights[:, cam_idx] = combined_weight.reshape(1,H,W,1)
        #print(f"weights = {weights.shape}\n")
        # normalize weights
        weights_sum = weights.sum(dim=1, keepdim=True)
        weights_normalized = weights / weights_sum.clamp(min=1e-8)
    
        #self.save_weights_for_debug(weights_normalized, 'camera_weights.txt')
        #emergency_exit()
        return weights_normalized
    
    def visualize_weights_heatmap(self, weights, save_dir='camera_weights'):
        """Generate a separate heatmap for each camera view."""
        os.makedirs(save_dir, exist_ok=True)
    
        B, N, H, W, C = weights.shape
        camera_names = ['CAM_FL', 'CAM_F', 'CAM_FR', 'CAM_BL', 'CAM_B', 'CAM_BR']
    
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
    
        for cam_idx, cam_name in enumerate(camera_names):
            cam_weights = weights[0, cam_idx, :, :, 0].cpu().numpy()  # [H, W]
        
            im = axes[cam_idx].imshow(cam_weights, cmap='hot', interpolation='nearest')
            axes[cam_idx].set_title(f'{cam_name}\nMean: {cam_weights.mean():.4f}, Max: {cam_weights.max():.4f}')
            axes[cam_idx].set_xlabel('Width')
            axes[cam_idx].set_ylabel('Height')
        
            plt.colorbar(im, ax=axes[cam_idx], fraction=0.046, pad=0.04)
        
            stats_text = f'Min: {cam_weights.min():.4f}\nNon-zero: {(cam_weights > 0.01).mean():.1%}'
            axes[cam_idx].text(0.02, 0.98, stats_text, transform=axes[cam_idx].transAxes,
                          verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
        plt.tight_layout()
        combined_path = os.path.join(save_dir, 'all_cameras_heatmap.png')
        plt.savefig(combined_path, dpi=300, bbox_inches='tight')
        plt.close()
    
        # also save a separate heatmap for each camera
        for cam_idx, cam_name in enumerate(camera_names):
            cam_weights = weights[0, cam_idx, :, :, 0].cpu().numpy()
        
            plt.figure(figsize=(8, 6))
            im = plt.imshow(cam_weights, cmap='hot', interpolation='nearest')
            plt.title(f'{cam_name} - Weight Heatmap\n'
                    f'Mean: {cam_weights.mean():.4f}, Max: {cam_weights.max():.4f}, '
                    f'Min: {cam_weights.min():.4f}')
            plt.xlabel('Width')
            plt.ylabel('Height')
            plt.colorbar(im, label='Weight Value')
        
            # add grid
            plt.grid(True, alpha=0.3)
        
            individual_path = os.path.join(save_dir, f'{cam_name}_heatmap.png')
            plt.savefig(individual_path, dpi=300, bbox_inches='tight')
            plt.close()
    
        #print(f"Heatmaps saved to {save_dir}/")
        #emergency_exit()

    def save_weights_for_debug(self, weights, filename='weights_complete.txt'):
        """Save the complete weight matrix for debugging."""
        B, N, H, W, C = weights.shape
    
        with open(filename, 'w') as f:
            f.write("Complete Directional Weights Matrix\n")
            f.write("=" * 60 + "\n")
            f.write(f"Shape: {tuple(weights.shape)}\n")
            f.write(f"Outputting {N} camera views, each {H}x{W}\n\n")
    
            camera_names = [ 'CAM_FL', 'CAM_F', 'CAM_FR', 'CAM_BL', 'CAM_B', 'CAM_BR']
        
            for cam_idx, cam_name in enumerate(camera_names):
                cam_weights = weights[0, cam_idx, :, :, 0]  # first batch, take the first channel
            
                f.write(f"\n{'='*20} {cam_name} Camera Weights {'='*20}\n")
                f.write(f"Statistics: mean={cam_weights.mean():.6f}, "
                    f"max={cam_weights.max():.6f}, "
                    f"min={cam_weights.min():.6f}\n")
                f.write(f"Non-zero ratio: {(cam_weights > 0.01).float().mean():.2%}\n")
                f.write(f"Matrix {H}x{W}:\n")
            
                for h in range(H):
                    row_weights = cam_weights[h, :].cpu().numpy()
                    row_str = " ".join(f"{w:8.4f}" for w in row_weights)
                    f.write(f"Row{h:3d}: {row_str}\n")
            
                f.write("\n")  
            f.flush()
        print(f"Weights saved to {filename}")
        self.visualize_weights_heatmap(weights)

    def forward(self, images, Ks, RTs, translation, yaw_roll_pitch, post_RTs=None):
        #translation is car_trans


        images = images.permute(0, 1, 3, 4, 2).contiguous()
        #x = torch.Size([3, 6, 64, 40, 80])
        #topdown = self.ipm(x, Ks, RTs, car_trans, yaw_pitch_roll, post_RTs)
        B, N, H, W, C = images.shape
        #x = torch.Size([3, 6, 40, 80, 64])
        if self.z_roll_pitch:
            # z, roll, pitch = self.plane_esti(images)
            zs = translation[:, 2]
            rolls = yaw_roll_pitch[:, 1]
            pitchs = yaw_roll_pitch[:, 2]
            # zs += z
            # rolls += roll
            # pitchs += pitch
            planes = plane_grid(self.xbound, self.ybound, zs, torch.zeros_like(rolls), rolls, pitchs)
            planes = planes.repeat(N, 1, 1)
        else:
            planes = self.planes

        images = images.reshape(B*N, H, W, C)
        zs = torch.tensor([0.]).to(self.device_id)
        planes = planes.cpu().to(self.device_id)

        warped_fv_images = ipm_from_parameters(images, planes, Ks, RTs, self.h, self.w, self.extrinsic, post_RTs)
                    # ipm, maps camera-view images to BEV-view images
        
        warped_fv_images = warped_fv_images.reshape((B, N, self.h, self.w, C))
        
        '''
        if self.visual:
            warped_fv_images = self.mask_warped(warped_fv_images)

        if self.visual:
            warped_topdown = warped_fv_images[:, CAM_F] + warped_fv_images[:, CAM_B]  # CAM_FRONT + CAM_BACK
            warped_mask = warped_topdown == 0  # areas not covered by front/back cameras use other cameras
            #print(f"warped_mask_1 = {warped_mask}\n")
            warped_topdown[warped_mask] = warped_fv_images[:, CAM_FL][warped_mask] + warped_fv_images[:, CAM_FR][warped_mask]
            warped_mask = warped_topdown == 0
            #print(f"warped_mask_2 = {warped_mask}\n")
            warped_topdown[warped_mask] = warped_fv_images[:, CAM_BL][warped_mask] + warped_fv_images[:, CAM_BR][warped_mask]
            return warped_topdown.permute(0, 3, 1, 2).contiguous()
        '''
        if self.visual:
            # weighted fusion instead of priority filling
            weights = self.compute_camera_weights(warped_fv_images)
            #print(f"weights = {weights.shape}\n")
            warped_topdown = (warped_fv_images * weights).sum(dim=1)
            return warped_topdown.permute(0, 3, 1, 2).contiguous()
        else:
            warped_topdown, _ = warped_fv_images.max(1)
            warped_topdown = warped_topdown.permute(0, 3, 1, 2).contiguous()
            warped_topdown = warped_topdown.view(B, C, self.h, self.w)
            return warped_topdown


