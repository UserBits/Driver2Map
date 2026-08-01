from .driver2map import Driver2Map
from .ipm_net import IPMNet
from .pointpillar import PointPillar

def get_model(method, data_conf, args, instance_seg=True, embedded_dim=16, direction_pred=True, 
            angle_class=36, use_sd_map = True):
    if method == 'Driver2Map_cam':
        model = Driver2Map(data_conf, args, instance_seg=instance_seg, 
            embedded_dim=embedded_dim, direction_pred=direction_pred, 
            direction_dim=angle_class, lidar=False, use_sd_map = use_sd_map)
    elif method == 'Driver2Map_fusion':
        model = Driver2Map(data_conf, args, instance_seg=instance_seg, 
            embedded_dim=embedded_dim, direction_pred=direction_pred, 
            direction_dim=angle_class, lidar=True, use_sd_map = use_sd_map)
    else:
        raise NotImplementedError
    return model
