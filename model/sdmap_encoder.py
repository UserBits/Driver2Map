import torch
import torch.nn as nn
import torchvision.models as models
from torchsummary import summary
import math
from torchvision import transforms


def convrelu(in_channels, out_channels, kernel, padding):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=padding),
        nn.ReLU(inplace=True),
    )
    
import torch
import torch.nn as nn
import torch.nn.functional as F

class AffineTransform(nn.Module):
    """Affine transform (learn affine parameters from BEV features and SD Map), with the following features:
    1. Forced decoupling: a01 = 0, a10 = 0 (x/y transforms do not affect each other)
    2. Parameter clipping:
       - a00, a11 (scale) clipped to [0.75, 1.25]
       - tx, ty (translation) clipped to [-10, 10]
    3. Print a warning when parameters are out of bounds (but does not affect program execution)
    """

    def __init__(self, img_size=(200, 400)):
        super().__init__()
        self.img_h, self.img_w = img_size

        self.param_predictor = nn.Sequential(
            nn.Conv2d(3 + 64, 16, 3, padding=1),  # input: SD(3) + BEV(64)
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, 6)  # output 6 affine parameters [a00, a01, a02, a10, a11, a12]
        )
        
        # initialization: make the affine close to the identity matrix
        self.param_predictor[-1].weight.data.zero_()
        self.param_predictor[-1].bias.data.zero_()
        self.param_predictor[-1].bias.data[0] = 1.0  # a00
        self.param_predictor[-1].bias.data[4] = 1.0  # a11

    def forward(self, sd_map, bev_feat):
        combined_input = torch.cat([sd_map, bev_feat], dim=1)  # (B, 67, H, W)
        theta_raw = self.param_predictor(combined_input)  # (B, 6)
        theta = theta_raw.view(-1, 2, 3)  # (B, 2, 3)

        B, _, _ = theta.shape

        # =========================
        # 1. Forced decoupling: set a01 = 0, a10 = 0 (x and y transforms do not interfere)
        # =========================
        theta = theta.clone()  # create a copy to avoid in-place operation
        theta[:, 0, 1] = 0.0  # a01 = 0 (x is not affected by y)
        theta[:, 1, 0] = 0.0  # a10 = 0 (y is not affected by x)

        # =========================
        # 2. parameter clipping and range restriction
        # =========================

        # scale parameters: a00 (x direction), a11 (y direction) --> clip to [0.8, 1.25]
        a00 = theta[:, 0, 0]
        a11 = theta[:, 1, 1]

        if torch.any((a00 < 0.8) | (a00 > 1.25)):
            print(f"Param warning: a00 out of range, values <0.8 or >1.25, current range: [{a00.min().item():.3f}, {a00.max().item():.3f}]")
        if torch.any((a11 < 0.8) | (a11 > 1.25)):
            print(f"Param warning: a11 out of range, values <0.8 or >1.25, current range: [{a11.min().item():.3f}, {a11.max().item():.3f}]")

        a00_clamped = torch.clamp(a00, min=0.8, max=1.25)
        a11_clamped = torch.clamp(a11, min=0.8, max=1.25)

        theta = theta.clone()  # create a copy to avoid in-place operation
        theta[:, 0, 0] = a00_clamped
        theta[:, 1, 1] = a11_clamped

        # translation parameters: tx, ty --> clip to [-10, 10]
        tx = theta[:, 0, 2]
        ty = theta[:, 1, 2]

        if torch.any((tx < -20.0) | (tx > 20.0)):
            print(f"Param warning: tx out of range, values < -20 or > 20, current range: [{tx.min().item():.3f}, {tx.max().item():.3f}]")
        if torch.any((ty < -20.0) | (ty > 20.0)):
            print(f"Param warning: ty out of range, values < -20 or > 20, current range: [{ty.min().item():.3f}, {ty.max().item():.3f}]")

        tx_clamped = torch.clamp(tx, min=-20.0, max=20.0)
        ty_clamped = torch.clamp(ty, min=-20.0, max=20.0)

        theta = theta.clone()  # create a copy to avoid in-place operation
        theta[:, 0, 2] = tx_clamped
        theta[:, 1, 2] = ty_clamped

        grid = F.affine_grid(
            theta, 
            size=torch.Size([sd_map.size(0), 3, self.img_h, self.img_w]),
            align_corners=False
        )
        transformed_sd = F.grid_sample(
            sd_map, 
            grid, 
            mode='bilinear', 
            padding_mode='zeros', 
            align_corners=False
        )

        return transformed_sd


class ResUNetWithAlign(nn.Module):
    """ResNet UNet, alignment before feature extract"""

    def __init__(self, outC):
        super().__init__()

        self.alignment_module = AffineTransform(img_size=(200, 400))
        
        self.base_model = models.resnet18(pretrained=False)
        '''
        In the original Sat for HD Map, the satellite map is sampled using a pretrained ResNet-18.
        However, the SD Map image style, color distribution, and content differ greatly from natural images (ResNet pretrained data ImageNet),
        so the SD map sampler ResNet-18 is not pretrained
        '''
        # try setting pretrained to True, because False is too bad
        self.base_layers = list(self.base_model.children())

        self.layer0 = nn.Sequential(*self.base_layers[:3])  # size=(N, 64, x.H/2, x.W/2)
        self.layer0_1x1 = convrelu(64, 64, 1, 0)
        self.layer1 = nn.Sequential(*self.base_layers[3:5])  # size=(N, 64, x.H/4, x.W/4)
        self.layer1_1x1 = convrelu(64, 64, 1, 0)
        self.layer2 = self.base_layers[5]  # size=(N, 128, x.H/8, x.W/8)
        self.layer2_1x1 = convrelu(128, 256, 1, 0)

        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.conv_up3 = convrelu(256 + 512, 512, 3, 1)
        self.conv_up2 = convrelu(128 + 512, 256, 3, 1)
        self.conv_up1 = convrelu(64 + 256, 256, 3, 1)
        self.conv_up0 = convrelu(64 + 256, 128, 3, 1)

        self.conv_original_size0 = convrelu(3, 64, 3, 1)
        self.conv_original_size1 = convrelu(64, 64, 3, 1)
        self.conv_original_size2 = convrelu(64 + 128, 64, 3, 1)

        self.conv_last = nn.Conv2d(64, outC, 1)

    def forward(self, sd_map, bev_feat): 
        """
        Args:
            sd_map: (B, 3, 200, 400) SD Map
            bev_feat: (B, 64, 200, 400) BEV feature(for alignment only)
        Returns:
            out: (B, outC, 200, 400) sampled SD Map features
        """
        #aligned_sd = self.alignment_module(sd_map, bev_feat)  # (B, 3, 200, 400)
        aligned_sd = sd_map
        x_original = self.conv_original_size0(aligned_sd)
        x_original = self.conv_original_size1(x_original)

        layer0 = self.layer0(aligned_sd)
        layer1 = self.layer1(layer0)
        layer2 = self.layer2(layer1)

        layer2 = self.layer2_1x1(layer2)          # 256
        x = self.upsample(layer2)                      # 256
        layer1 = self.layer1_1x1(layer1)                    # 64

        x = torch.cat([x, layer1], dim=1)                           # 256 + 64
        x = self.conv_up1(x)                                        # 256

        x = self.upsample(x)                                       # 256 * 100 * 200
        layer0 = self.layer0_1x1(layer0)
        x = torch.cat([x, layer0], dim=1)
        x = self.conv_up0(x)

        x = self.upsample(x)                                                 # 128 * 200 * 400
        x = torch.cat([x, x_original], dim=1)
        x = self.conv_original_size2(x)

        out = self.conv_last(x)
        return out



if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = ResUNetWithAlign(64)
    model = model.to(device)
    
    sd_map = torch.randn(2, 3, 200, 400).to(device)
    bev_feat = torch.randn(2, 64, 200, 400).to(device)
    
    print("sdmap_encoder: Input SD Map: ", sd_map.shape)
    print("Input BEV Feature: ", bev_feat.shape)
    
    output = model(sd_map, bev_feat)
    print("Output Feature:", output.shape)
    

    try:
        summary(model, input_size=[(3, 200, 400), (64, 200, 400)])
    except:
        print("Summary requires special handling for multiple inputs, skipping...")