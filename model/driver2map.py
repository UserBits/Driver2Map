import torch
from torch import nn
from loss import SimpleLoss, DiscriminativeLoss
from .homography import bilinear_sampler, IPM
from .utils import plane_grid_2d, get_rot_2d, cam_to_pixel
from .pointpillar import PointPillarEncoder
from .base import CamEncode, BevEncode, PriorMapEncoder
from data.utils import gen_dx_bx
from .resunet import ResNetUNet
from .attention import Fusion_Atten
from .swin_t import Fusion_SwinTrans
from .deform_t import FusionDeTrans
from .masked_t import Fusion_Atten_Masked
from .masked_seg_t import Fusion_Atten_Masked_Seg
from .sdmap_encoder import ResUNetWithAlign
from .mae_head import vit_base_patch8 # hdmap finetune/refinement module

class ViewTransformation(nn.Module):   # Neural view transformer mentioned in HD Map Net
    # Does not change the number of views
    def __init__(self, fv_size, bv_size, n_views=6):
        super(ViewTransformation, self).__init__()
        self.n_views = n_views
        self.hw_mat = []
        self.bv_size = bv_size
        fv_dim = fv_size[0] * fv_size[1]
        bv_dim = bv_size[0] * bv_size[1]
        for i in range(self.n_views):
            fc_transform = nn.Sequential(
                nn.Linear(fv_dim, bv_dim),
                nn.ReLU(),
                nn.Linear(bv_dim, bv_dim),
                nn.ReLU()
            )
            self.hw_mat.append(fc_transform)
        self.hw_mat = nn.ModuleList(self.hw_mat)

    def forward(self, feat):
        B, N, C, H, W = feat.shape
        feat = feat.view(B, N, C, H*W)
        outputs = []
        for i in range(N):
            output = self.hw_mat[i](feat[:, i]).view(B, C, self.bv_size[0], self.bv_size[1])
            outputs.append(output)
        outputs = torch.stack(outputs, 1)
        return outputs


class Driver2Map(nn.Module):
    def __init__(self, data_conf, args, instance_seg=True, embedded_dim=16, 
            direction_pred=True, direction_dim=36, lidar=False, use_sd_map = True):
        super(Driver2Map, self).__init__()
        self.camC = 64
        self.priormapC = 64
        self.hiddenC = 256
        self.downsample = 16
        self.fusion_mode = args.fusion_mode
        #print(f"Driver2Map reg: use_sd_map = {use_sd_map}\n")
        dx, bx, nx = gen_dx_bx(data_conf['xbound'], data_conf['ybound'], data_conf['zbound'])
        final_H, final_W = nx[1].item(), nx[0].item()

        self.camencode = CamEncode(self.camC)
        self.prior_map_encoder = PriorMapEncoder(self.priormapC)
        if use_sd_map:
            self.sd_map_encoder = ResUNetWithAlign(self.priormapC)
        
        fv_size = (data_conf['image_size'][0]//self.downsample, data_conf['image_size'][1]//self.downsample)
        bv_size = (final_H//5, final_W//5)
        self.view_fusion = ViewTransformation(fv_size=fv_size, bv_size=bv_size)

        res_x = bv_size[1] * 3 // 4
        ipm_xbound = [-res_x, res_x, 4*res_x/final_W]
        ipm_ybound = [-res_x/2, res_x/2, 2*res_x/final_H]
        self.ipm = IPM(args, ipm_xbound, ipm_ybound, N=6, C=self.camC, visual=True, extrinsic=True)
        self.up_sampler = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        if args.hdmap_finetune: 
            self.mae_head = vit_base_patch8(
                data_conf=data_conf, 
                instance_seg=instance_seg, 
                embedded_dim=embedded_dim, 
                direction_pred=direction_pred, 
                direction_dim=direction_dim, 
                lidar=lidar,
                img_size=(200, 400))
        
        # self.up_sampler = nn.Upsample(scale_factor=5, mode='bilinear', align_corners=True)

        # self.loss_fn = SimpleLoss(args.pos_weight)
        # self.embedded_loss_fn = DiscriminativeLoss(args.embedding_dim, args.delta_v, args.delta_d)
        # self.direction_loss_fn = torch.nn.BCELoss(reduction='none')

        self.lidar = lidar
        if lidar:
            self.pp = PointPillarEncoder(128, data_conf['xbound'], data_conf['ybound'], data_conf['zbound'])
            self.bevencode = BevEncode(inC=self.camC+self.priormapC+128, outC=data_conf['num_channels'], instance_seg=instance_seg, embedded_dim=embedded_dim, direction_pred=direction_pred, direction_dim=direction_dim+1)
        else:
            self.bevencode = BevEncode(inC=self.camC+self.priormapC, outC=data_conf['num_channels'], instance_seg=instance_seg, embedded_dim=embedded_dim, direction_pred=direction_pred, direction_dim=direction_dim+1)
            if args.fusion_mode == 'attention':
                self.fusion = Fusion_Atten(bev_channels=self.camC, prior_channels=self.priormapC, hidden_c=self.hiddenC)
            elif args.fusion_mode == 'swin-atten':
                self.fusion = Fusion_SwinTrans(bev_channels=self.camC, prior_channels=self.priormapC, hidden_c=self.hiddenC, align_fusion=args.align_fusion, img_size=(args.satellite_img_h, args.satellite_img_w), use_fine_align=args.use_fine_align)
            elif args.fusion_mode == 'deform-atten':
                self.fusion = FusionDeTrans(bev_channels=self.camC, prior_channels=self.priormapC, hidden_c=self.hiddenC)
            elif args.fusion_mode == 'masked-atten':
                self.fusion = Fusion_Atten_Masked(bev_channels=self.camC, prior_channels=self.priormapC, hidden_c=self.hiddenC)
            elif args.fusion_mode == 'seg-masked-atten':
                self.seg = ResNetUNet(self.priormapC)
                self.fusion = Fusion_Atten_Masked_Seg(bev_channels=self.camC, prior_channels=self.priormapC, 
                                hidden_c=self.hiddenC, align_fusion=args.align_fusion, 
                                img_size=(args.satellite_img_h, args.satellite_img_w), use_sd_map = use_sd_map,
                                use_fine_align=args.use_fine_align)
            else:
                print("\n\n\nfusion not registered\n\n\n")
    def get_Ks_RTs_and_post_RTs(self, intrins, rots, trans, post_rots, post_trans):
        B, N, _, _ = intrins.shape
        Ks = torch.eye(4, device=intrins.device).view(1, 1, 4, 4).repeat(B, N, 1, 1)

        Rs = torch.eye(4, device=rots.device).view(1, 1, 4, 4).repeat(B, N, 1, 1)
        Rs[:, :, :3, :3] = rots.transpose(-1, -2).contiguous()
        Ts = torch.eye(4, device=trans.device).view(1, 1, 4, 4).repeat(B, N, 1, 1)
        Ts[:, :, :3, 3] = -trans
        RTs = Rs @ Ts

        post_RTs = None

        return Ks, RTs, post_RTs

    def get_cam_feats(self, x):
        B, N, C, imH, imW = x.shape
        #print(f"\nget_cam_feats: B,N,C,imH,imW = {B, N, C, imH, imW}\n")
        x = x.view(B*N, C, imH, imW)
        x = self.camencode(x)
        x = x.view(B, N, self.camC, imH//self.downsample, imW//self.downsample)
        #print(f"final shape of x = {x.shape}\n")
        return x

    def forward(self, img, trans, rots, intrins, post_trans, post_rots, lidar_data, lidar_mask, car_trans, yaw_pitch_roll, map_prior, sd_map, use_sd_map=True):
        #print(f"in Driver2Map.py: prior_map = {map_prior.shape}, sd_map = {sd_map.shape}")
        # Both are batchsize x 3 x 200 x 400
        x = self.get_cam_feats(img)
        x = self.view_fusion(x)  
        #print(f"Driver2Map fwd: use_sd_map = {use_sd_map}\n")
        #print(f"after fusion x = {x.shape}\n")
        '''
        get_cam_feats: B,N,C,imH,imW = (3, 6, 3, 128, 352)

        final shape of x = torch.Size([3, 6, 64, 8, 22])

        after fusion x = torch.Size([3, 6, 64, 40, 80])
        after ipm: topdown = torch.Size([3, 64, 100, 200])
        after up_sampler = torch.Size([3, 64, 200, 400])
        '''
        # fusion is not feature fusion; it does not change the number of views
        Ks, RTs, post_RTs = self.get_Ks_RTs_and_post_RTs(intrins, rots, trans, post_rots, post_trans)
        topdown = self.ipm(x, Ks, RTs, car_trans, yaw_pitch_roll, post_RTs)
        #print(f"after ipm: topdown = {topdown.shape}")
        topdown = self.up_sampler(topdown)
        #print(f"after up_sampler = {topdown.shape}\n")

        prior_features = self.prior_map_encoder(map_prior)
        # i.e. F_sat, batch_size x 64 x 200 x 400
        if use_sd_map:
            sd_features = self.sd_map_encoder(sd_map, topdown)   
        else:
            sd_features = prior_features
        # Initially, align SD Map and prior_map (satellite map) features
        # Now align SD Map with BEV features, since BEV positions are accurate, this is more appropriate
        # SD Map is also sampled with resnet, but alignment is achieved via cropping, scaling, and translation

        #print(f"prior_features = {prior_features.shape}") # batchsize x 64 x 200 x 400
        #print(f"sd_features = {sd_features.shape}")

        if self.lidar:
            lidar_feature = self.pp(lidar_data, lidar_mask)
            topdown = torch.cat([topdown, lidar_feature], dim=1)
        if self.fusion_mode in ['seg-masked-atten']:
            segmentation = self.seg(map_prior)
            topdown = self.fusion(topdown, prior_features, sd_features, segmentation, use_sd_map = use_sd_map)
        else:
            topdown = self.fusion(topdown, prior_features)
        # The fusion above performs two-stage fusion, including feature-level and bev-level

        # topdown here is the final fused_features after align, ready for the output head
        seg = self.bevencode(topdown)
        if hasattr(self, 'mae_head'):
            #print(f"has attr: mae_head, before = {seg[0].shape, seg[1].shape, seg[2].shape}")
            refined = self.mae_head(seg[0])
            return refined
        else:
            return seg
