import torch
from torch import nn
#from functools import partial
import timm.models.vision_transformer
from .base import BevEncode


# Encode and then decode the original bevencode output to obtain the final output refined by the HD Map Module
# This is the pretrained HD Map Prior Transformer module and the convolutional BEV output head


class ConvBNReLU(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1, padding=1,
                 dilation=1, groups=1, bias=False, has_relu=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=kernel_size,
                              stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU(inplace=True)
        self.has_relu = has_relu

    def forward(self, x):
        feat = self.conv(x)
        feat = self.bn(feat)
        if self.has_relu:
            return self.relu(feat)
        return feat
    
class HDPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x)
        return x


class MapVisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self,
                 data_conf=None, 
                 instance_seg=True, 
                 embedded_dim=16, 
                 direction_pred=True, 
                 direction_dim=36, 
                 lidar=None,
                 **kwargs):
        super(MapVisionTransformer, self).__init__(**kwargs)
        self.bev_head = BevEncode(inC=kwargs['embed_dim'],   #embed_dim=768,
                                   outC=data_conf['num_channels'], 
                                   instance_seg=instance_seg, 
                                   embedded_dim=embedded_dim, 
                                   direction_pred=direction_pred, 
                                   direction_dim=direction_dim+1)
        patch_h = data_conf['ybound'][1] - data_conf['ybound'][0]  # 30.0
        patch_w = data_conf['xbound'][1] - data_conf['xbound'][0]  # 60.0
        self.canvas_h = int(patch_h / data_conf['ybound'][2])           # 200
        self.canvas_w = int(patch_w / data_conf['xbound'][2])           # 400
        self.conv_up = nn.Sequential(
                nn.ConvTranspose2d(kwargs['embed_dim'], kwargs['embed_dim'], kernel_size=4, stride=2, padding=1),
                nn.ConvTranspose2d(kwargs['embed_dim'], kwargs['embed_dim'], kernel_size=4, stride=2, padding=1),
                nn.Upsample(size=(self.canvas_h, self.canvas_w), mode='bilinear', align_corners=False),
                ConvBNReLU(kwargs['embed_dim'], kwargs['embed_dim'], 1, stride=1, padding=0, has_relu=False),
            )
        self.map_patch_embed = HDPatchEmbed(kwargs['img_size'], kwargs['patch_size'], kwargs['in_chans'], kwargs['embed_dim'])

    def forward_features(self, x):
        B = x.shape[0] # (b,c,h,w)
        # import pdb; pdb.set_trace()
        x = self.map_patch_embed(x) # (b,dim,12,25), patchsize=8, so img_size=(200,400)

        _, dim, h, w = x.shape
        x = x.flatten(2).transpose(1, 2).contiguous() # (b,n,dim)
        x = x + self.pos_embed[:, :-1]
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)
        
        x = self.norm(x)
        outcome = x.permute(0,2,1).reshape(B, dim, h, w).contiguous() # ensure memory contiguity
        outcome = self.conv_up(outcome)
        return outcome
    
    def forward(self, x):
        x = self.forward_features(x)
        x = self.bev_head(x)
        # the bev head used here is for decoding the output
        #print(f"output x = {x[0].shape, x[1].shape, x[2].shape}")
        return x

def vit_base_patch8(**kwargs):  # kwargs: accepts any number of keyword arguments, stored as a dict
    model = MapVisionTransformer(
        patch_size=8, 
        embed_dim=768, 
        depth=12, 
        num_heads=12, 
        mlp_ratio=4, 
        qkv_bias=True,
        in_chans=4,
        **kwargs)
    return model
'''
#for module test only
class Vit(nn.Module):
    def __init__(self,  
                 data_conf,
                  
                 instance_seg=True, 
                 embedded_dim=16, 
                 direction_pred=True, 
                 direction_dim=36, 
                 lidar=False):
        super(Vit, self).__init__()
    
        self.mae_head = vit_base_patch8(
            data_conf=data_conf, 
            instance_seg=True, 
            embedded_dim=16, 
            direction_pred=True, 
            direction_dim=36, 
            lidar=False,
            img_size=(200, 400))
    def forward(self, x):
        return self.mae_head(x)

# CUDA_VISIBLE_DEVICES=1 python -m model.mae_head
if __name__ == "__main__":
    from torchsummary import summary
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_conf = {
        'num_channels': 3 + 1, # 4 classes: background + 3 classes
        #'image_size': (128, 352),
        'xbound': [-30.0, 30.0, 0.15], #60m*30m, bev_size:400*200
        'ybound': [-15.0, 15.0, 0.15],
        'zbound': [-10.0, 10.0, 20.0],
        'dbound': [4.0, 45.0, 1.0],
        'thickness': 5,
        'angle_class': 36,
        'patch_w': 20, 
        'patch_h': 20, 
        'sd_map_path': './data_osm/osm',
    }
    model  = Vit(data_conf)
    model = model.to(device)
    model.eval()
    
    print(f"Model structure:\n{model}")
    
    B = 2  # batch size
    torch.manual_seed(42)  
    
    x = torch.randn(B, 4, 200, 400).to(device)   # torch.Size([B, 4, 200, 400])
    #x2 = torch.randn(B, 16, 200, 400).to(device)  # torch.Size([B, 16, 200, 400])  
    #x3 = torch.randn(B, 37, 200, 400).to(device)  # torch.Size([B, 37, 200, 400])
    
    print(f"\nInput shape:")
    print(f"x[0]: {x.shape}")

    
    try:
        with torch.no_grad():
            output = model(x)  
            
        print(f"output[0] (bev_semantic): {output[0].shape}")
        print(f"output[1] (instance_seg): {output[1].shape}")
        print(f"output[2] (direction): {output[2].shape}")
        
        print(f"\n" + "="*50)
        print("Torch Summary:")
        print("="*50)
        
        summary(model, input_size=(4, 200, 400), batch_size=B, device=str(device))
        
    except Exception as e:
        print(f"\nforward error: {e}")
        import traceback
        traceback.print_exc()
    
    # additionally analyze model parameters
    print(f"\n" + "="*50)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")

    print(f"\nParameter statistics per component:")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.ConvTranspose2d)):
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                print(f"{name}: {params:,} params")
    print("\n=== Test parameter loading ===")
    try:
        # assume test.pt file exists
        state_dict = torch.load('./model/mae_head_and_seg_head.pt')
        print(f"Loaded state_dict contains {len(state_dict)} params")
        
        # record original model parameters (for comparison)
        original_params = {k: v.clone() for k, v in model.state_dict().items()}
        
        # try to load parameters (strict=False)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        
        print(f"\n=== Parameter loading results ===")
        print(f"Missing keys (missing_keys): {len(missing_keys)}")
        if missing_keys:
            print("Missing params:")
            for key in missing_keys[:10]:  # only show the first 10
                print(f"  - {key}")
            if len(missing_keys) > 10:
                print(f"  ... and {len(missing_keys)-10} more")

        print(f"\nUnexpected keys (unexpected_keys): {len(unexpected_keys)}")
        if unexpected_keys:
            print("Unexpected params:")
            for key in unexpected_keys[:10]:  # only show the first 10
                print(f"  - {key}")
            if len(unexpected_keys) > 10:
                print(f"  ... and {len(unexpected_keys)-10} more")
        
        # check which parameters actually changed
        changed_params = []
        for key in original_params:
            if key in state_dict:
                if not torch.equal(original_params[key], state_dict[key]):
                    changed_params.append(key)
            # if key is not in state_dict, it is a missing key
        
        print(f"\nParams actually updated: {len([k for k in state_dict if k in original_params])}")
        print(f"Params with changed values: {len(changed_params)}")

        if changed_params:
            print("Examples of changed params:")
            for key in changed_params[:5]:
                print(f"  - {key}: {original_params[key].shape}")
        
    except FileNotFoundError:
        print("Warning: .pt file not found, skipping parameter loading test")
    except Exception as e:
        print(f"Param load error: {e}")
'''