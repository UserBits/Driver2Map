import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv2d, Dropout, Softmax, Linear, LayerNorm
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from .align import AlignFusion

#align_fusion is the module for bev-level fusion

class Fusion_Atten_Masked_Seg(nn.Module):
    def __init__(self,
                 bev_channels, prior_channels, hidden_c, align_fusion,
                 img_size=(200, 400), patch_size=(10, 10),
                 decoder_layers=3, dropout=0.1,
                 dis=5,
                 num_heads=8, mlp_ratio=4, drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, use_sd_map = True,
                 use_fine_align=True
                 ):
        super(Fusion_Atten_Masked_Seg, self).__init__()
        self.img_size = img_size
        self.patch_size = patch_size[0]
        self.grid_size = (int(img_size[0] / patch_size[0]), int(img_size[1] / patch_size[1]))
        self.n_patches = self.grid_size[0] * self.grid_size[1]
        self.bev_channels = bev_channels
        self.prior_channels = prior_channels
        self.hidden_c = hidden_c
        self.drop_out = dropout
        #print(f"Attn reg: use_sd_map = {use_sd_map}\n")
        self.patch_embedding = PatchEmbed(bev_in_channels=self.bev_channels, 
                prior_in_channels=self.prior_channels, out_channels=self.hidden_c, 
                img_size=self.img_size, use_sd_map = use_sd_map)
        self.decoder_layers = decoder_layers
        
        if use_sd_map:
            self.self_attn = SelfAttnLayer(dim=hidden_c, input_resolution=self.grid_size,
                                    num_heads=num_heads, 
                                    mlp_ratio=mlp_ratio,
                                    drop=drop, 
                                    norm_layer=norm_layer)
            self.enhance_query = TransformerDecoderLayer(dim=hidden_c, input_resolution=self.grid_size,
                                    num_heads=num_heads, 
                                    mlp_ratio=mlp_ratio,
                                    drop=drop, 
                                    norm_layer=norm_layer)

        self.decoder = nn.ModuleList([
            TransformerDecoderLayer(dim=hidden_c, input_resolution=self.grid_size,
                                 num_heads=num_heads, 
                                 mlp_ratio=mlp_ratio,
                                 drop=drop, 
                                 norm_layer=norm_layer)
            for i in range(self.decoder_layers)])
        self.expand = nn.Linear(self.hidden_c, (self.patch_size**2)*self.bev_channels, bias=False)
        self.drop = Dropout(self.drop_out)
        self.dis = dis
        self.get_mask = Mask(bev_channels, num_heads, patch_size, self.grid_size, self.dis)
        
        self.align_fusion = align_fusion #True or False


        #alignfusion is the module for bev-level fusion
        if self.align_fusion:
            self.alignfusion = AlignFusion(self.bev_channels, self.bev_channels//2, use_fine_align=use_fine_align)

    def forward(self, bev_features, prior_features, sd_features, segmentation, use_sd_map = True):
        if use_sd_map:
            bev_embedding, prior_embedding, sd_embedding = self.patch_embedding(bev_features, prior_features, sd_features, use_sd_map = use_sd_map)
        else:
            bev_embedding, prior_embedding = self.patch_embedding(bev_features, prior_features, sd_features, use_sd_map = use_sd_map)
        
        base_query = bev_embedding # completed patch embedding and position embedding
        #print(f"Attn fwd: use_sd_map = {use_sd_map}\n")
        ''' 
            base_query & sd features: cross attention, to obtain augmented query
            sd_embedding: Q
            query_feat(base query): K, V
        '''
        if use_sd_map:
            base_query = self.self_attn(base_query, attn_mask = None)
            query_feat = self.enhance_query(base_query, sd_embedding, attn_mask = None)
            # swapped position, sd map serves as k,v
            #print(f"transformer: before = {base_query.shape}, after = {query_feat.shape}")
            # enhanced/augmented query
        else:
            query_feat = base_query

        mask = self.get_mask(segmentation) #seg mask + dis mask
        for i in range(self.decoder_layers):
            query_feat = self.decoder[i](query_feat, prior_embedding, attn_mask=mask)
        # passes through three identical transformer decoder layers

        bsz, n_patch, hidden = query_feat.size()  # (B, H/patch_size, W/patch_size, c_hidden)
        query_feat = self.expand(query_feat)  # Linear, (B, H/patch_size * W/patch_size, patch_size**2*c_bev)
        query_feat = self.drop(query_feat) #Dropout
        #print(f"query_feat = {query_feat.shape}\n")
        x = query_feat.permute(0, 2, 1)
        x = x.contiguous().view(bsz, self.bev_channels, self.img_size[0],
                                self.img_size[1])  # (B, H, W, c_bev)
        if self.align_fusion:
            prior_features = self.alignfusion(prior_features, x)
        #x: refined features, prior_features: satellite features
        return torch.cat([x, prior_features], dim=1)


class PatchEmbed(nn.Module):
    def __init__(self, bev_in_channels, prior_in_channels, out_channels, img_size=(200,400), patch_size=(10, 10), dropout_rate=0.1, use_sd_map = True):
        super(PatchEmbed, self).__init__()
        self.img_size = img_size
        self.patch_size = patch_size[0]

        self.grid_size = (int(img_size[0] / patch_size[0]), int(img_size[1] / patch_size[1]))
        self.n_patches = self.grid_size[0] * self.grid_size[1]

        self.bev_patch_embedding = Conv2d(in_channels=bev_in_channels,
                                          out_channels=out_channels,
                                          kernel_size=self.patch_size,
                                          stride=self.patch_size)
        self.prior_patch_embedding = Conv2d(in_channels=prior_in_channels,
                                            out_channels=out_channels,
                                            kernel_size=self.patch_size,
                                            stride=self.patch_size)
        if use_sd_map:
            self.sd_patch_embedding = Conv2d(in_channels=prior_in_channels,
                                                out_channels=out_channels,
                                                kernel_size=self.patch_size,
                                                stride=self.patch_size)

        # To do: follow Transfusion and use PositionEmbeddingLearned to replace the learnable parameters
        self.position_embedding_bev = nn.Parameter(torch.zeros([1, self.n_patches, out_channels]))
        self.position_embedding_prior = nn.Parameter(torch.zeros([1, self.n_patches, out_channels]))
        
        if use_sd_map:
            self.position_embedding_sd = nn.Parameter(torch.zeros([1, self.n_patches, out_channels]))

        self.dropout = Dropout(dropout_rate)

        # x   [B, C, H, W]
    def forward(self, bev_feature, prior_feature, sd_feature, use_sd_map = True):
        #print("in masked_seg_t.py:", bev_feature.shape, prior_feature.shape)
        bev_feature = self.bev_patch_embedding(bev_feature)  # [B, C_hidden, gird_size[0], grid_size[1]]
        bev_feature = bev_feature.flatten(2).transpose(-1, -2)  # [B, n_patches, hidden]

        prior_feature = self.prior_patch_embedding(prior_feature)
        prior_feature = prior_feature.flatten(2).transpose(-1, -2)

        if use_sd_map:
            sd_feature = self.sd_patch_embedding(sd_feature)
            sd_feature = sd_feature.flatten(2).transpose(-1, -2)

        bev_embedding = bev_feature + self.position_embedding_bev # use element-wise addition for position embedding
        bev_embedding = self.dropout(bev_embedding)

        prior_embedding = prior_feature + self.position_embedding_prior
        prior_embedding = self.dropout(prior_embedding)

        if use_sd_map:
            sd_embedding = sd_feature + self.position_embedding_sd
            sd_embedding = self.dropout(sd_embedding)
            return bev_embedding, prior_embedding, sd_embedding # completed the entire PE process (patch embedding & position embedding)
        else:
            return bev_embedding, prior_embedding


class Mask(nn.Module):
    def __init__(self, c_in, num_heads, patch_size, grid_size, dis):
        super(Mask, self).__init__()
        self.dis = dis #dis = 5
        self.num_heads = num_heads
        self.patch_size = patch_size[0]
        self.grid_size = grid_size

        self.dis_mask = self.get_distance_mask(dis)
        self.conv = Conv2d(in_channels=c_in,
                                          out_channels=1,
                                          kernel_size=self.patch_size,
                                          stride=self.patch_size)
    def forward(self, x):
        # x is the segmentation_mask
        dis_mask = self.dis_mask.to(x)
        dis_mask = dis_mask.unsqueeze(0)
        x = self.conv(x)
        b, _, _, _ = x.shape
        x = x.repeat(1, self.num_heads, 1, 1).flatten(2).view(b*self.num_heads,-1)
        x = x.unsqueeze(1)
        # print(dis_mask.shape)
        # print(x.shape)
        x = x + dis_mask # sum of two masks
        # print(x.shape)
        return x
    def get_distance_mask(self, dis):
        mask = torch.zeros((self.grid_size[0], self.grid_size[1], self.grid_size[0], self.grid_size[1]))
        for x1 in range(self.grid_size[0]):
            for y1 in range(self.grid_size[1]):
                for x2 in range(self.grid_size[0]):
                    for y2 in range(self.grid_size[1]):
                        mask[x1][y1][x2][y2] =  - 0.01 * (abs(x1-x2) + abs(y1-y2)) ** 2
                        # if abs(x1-x2) <= dis and abs(y1-y2) <= dis:
                        #     mask[x1][y1][x2][y2] = float('-inf')
        return mask.view(self.grid_size[0]*self.grid_size[1], self.grid_size[0]*self.grid_size[1])


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerDecoderLayer(nn.Module):
    r""" Swin Transformer Block.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, input_resolution, num_heads,
                 mlp_ratio=4., drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.mlp_ratio = mlp_ratio

        self.norm1 = norm_layer(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        # drop_path: randomly drop some residual blocks
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, y, attn_mask=None): # x: query, y: k,v
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)  # B,H*W,C

        y = self.norm1(y)

        x = self.cross_attn(x, y, y, attn_mask=attn_mask)[0]

        # FFN + Residual Connection
        x = shortcut + self.drop_path(x)  # residual add
        x = x + self.drop_path(self.mlp(self.norm2(x))) #norm, linear, dropout
        # linear acts as feed forward

        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, " \
               f"window_size={self.window_size}, shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"

    def flops(self):
        flops = 0
        H, W = self.input_resolution
        # norm1
        flops += self.dim * H * W
        # W-MSA/SW-MSA
        nW = H * W / self.window_size / self.window_size
        flops += nW * self.attn.flops(self.window_size * self.window_size)
        # mlp
        flops += 2 * H * W * self.dim * self.dim * self.mlp_ratio
        # norm2
        flops += self.dim * H * W
        return flops

class SelfAttnLayer(nn.Module):
    r""" This module including self-attention, add & norm

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, input_resolution, num_heads,
                 mlp_ratio=4., drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.mlp_ratio = mlp_ratio

        self.norm1 = norm_layer(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        # drop_path: randomly drop some residual blocks
        self.norm2 = norm_layer(dim)
        #mlp_hidden_dim = int(dim * mlp_ratio)
        #self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, attn_mask=None): # x: query, y: k,v
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        y = x
        x = self.norm1(x)  # B,H*W,C

        y = self.norm1(y)

        x = self.self_attn(x, y, y, attn_mask=attn_mask)[0]  #self attention

        # FFN + Residual Connection
        x = shortcut + self.drop_path(x)  # residual add
        x = self.norm2(x)
        #x = x + self.drop_path(self.mlp(self.norm2(x))) #norm, linear, dropout
        # linear acts as feed forward

        return x
