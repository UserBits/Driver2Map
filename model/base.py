import torch
import torch.nn as nn

from efficientnet_pytorch import EfficientNet
from torchvision.models.resnet import resnet18
from .resunet import ResNetUNet


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()

        self.up = nn.Upsample(scale_factor=scale_factor, mode='bilinear',
                              align_corners=True)

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x1 = torch.cat([x2, x1], dim=1)
        return self.conv(x1)


class CamEncode(nn.Module):
    def __init__(self, C):
        super(CamEncode, self).__init__()
        self.C = C

        # self.trunk = EfficientNet.from_pretrained("efficientnet-b0")
        self.trunk = EfficientNet.from_name('efficientnet-b0')
        checkpoint = torch.load('./model/adv-efficientnet-b0-b64d5a18.pth', map_location=torch.device('cpu'))
        self.trunk.load_state_dict(checkpoint)
        self.up1 = Up(320+112, self.C)

    def get_eff_depth(self, x):
        #Adapted from EfficientNet-B0
        endpoints = dict()

        # Stem
        x = self.trunk._swish(self.trunk._bn0(self.trunk._conv_stem(x)))
        prev_x = x

        # Blocks
        for idx, block in enumerate(self.trunk._blocks):
            drop_connect_rate = self.trunk._global_params.drop_connect_rate
            if drop_connect_rate:
                drop_connect_rate *= float(idx) / len(self.trunk._blocks)  # scale drop connect_rate
            
            x = block(x, drop_connect_rate=drop_connect_rate)
            if prev_x.size(2) > x.size(2):
                endpoints['reduction_{}'.format(len(endpoints)+1)] = prev_x
            prev_x = x

        # Head
        endpoints['reduction_{}'.format(len(endpoints)+1)] = x
        x = self.up1(endpoints['reduction_5'], endpoints['reduction_4'])
        return x

    def forward(self, x):
        return self.get_eff_depth(x)


class BevEncode(nn.Module):
    def __init__(self, inC, outC, instance_seg=True, embedded_dim=16, 
                direction_pred=True, direction_dim=37):
        #self.bevencode = BevEncode(inC=self.camC+self.priormapC = 128,
    # outC=data_conf['num_channels'], output channels = classes+1 = 4: divider, crossing, boundary, background
        #  instance_seg=instance_seg=True, embedded_dim=embedded_dim=16, 
        # direction_pred=direction_pred=True, 
        # direction_dim=direction_dim+1=36+1)
        
        super(BevEncode, self).__init__()
        trunk = resnet18(pretrained=False, zero_init_residual=True)
        # load a ResNet18 structure (not pretrained)
        # zero_init_residual=True: initialize the BN layer weights at the end of residual blocks to 0, helps stabilize early training

        self.conv1 = nn.Conv2d(inC, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        # bx128x200x400 --> bx64x100x200
        self.bn1 = trunk.bn1 #batch norm
        self.relu = trunk.relu

        self.layer1 = trunk.layer1
        self.layer2 = trunk.layer2
        self.layer3 = trunk.layer3

        self.up1 = Up(64 + 256, 256, scale_factor=4)
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear',
                        align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, outC, kernel_size=1, padding=0),
        )

        self.instance_seg = instance_seg
        if instance_seg:
            self.up1_embedded = Up(64 + 256, 256, scale_factor=4)
            self.up2_embedded = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear',
                            align_corners=True),
                nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, embedded_dim, kernel_size=1, padding=0),
            )

        self.direction_pred = direction_pred
        if direction_pred:
            self.up1_direction = Up(64 + 256, 256, scale_factor=4)
            self.up2_direction = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear',
                            align_corners=True),
                nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, direction_dim, kernel_size=1, padding=0),
            )

    def forward(self, x):
        #print(f"bev encode(output head) input x = {x.shape}")
        '''
        bev encode(output head) input x = torch.Size([B, 128, 200, 400])
    bev encode output shape x, x_embedded, x_direction = 
    (torch.Size([B, 4, 200, 400]), torch.Size([B, 16, 200, 400]), torch.Size([B, 37, 200, 400])) 
        '''
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x1 = self.layer1(x)
        x = self.layer2(x1)
        x2 = self.layer3(x)

        x = self.up1(x2, x1)
        x = self.up2(x)

        if self.instance_seg:
            x_embedded = self.up1_embedded(x2, x1)
            x_embedded = self.up2_embedded(x_embedded)
        else:
            x_embedded = None

        if self.direction_pred:
            x_direction = self.up1_direction(x2, x1)
            x_direction = self.up2_direction(x_direction)
        else:
            x_direction = None
        #print(f"bev encode output shape x, x_embedded, x_direction = {x.shape, x_embedded.shape, x_direction.shape} ")
        return x, x_embedded, x_direction


class PriorMapEncoder(nn.Module):
    # Convert satellite map tiles from H*W*3 to H*W*C, C=64
    def __init__(self, c):
        super(PriorMapEncoder, self).__init__()
        self.inC = 3
        self.outC = c
        self.encoder = ResNetUNet(c)

    def forward(self, x):
        return self.encoder(x)
