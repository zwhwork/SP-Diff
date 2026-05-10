from copy import deepcopy

from utils.registry import METRIC_REGISTRY
from .psnr_ssim import calculate_psnr, calculate_ssim

__all__ = ['calculate_psnr', 'calculate_ssim']


def calculate_metric(data, opt):
    """Calculate metric from data and options.

    Args:
        opt (dict): Configuration. It must contain:
            type (str): Model type.
    """
    opt = deepcopy(opt)
    metric_type = opt.pop('type')
    # metric = METRIC_REGISTRY.get(metric_type)(**data, **opt)
    if metric_type in ['lpips', 'niqe']:  # 这些指标不需要 crop_border
        metric = METRIC_REGISTRY.get(metric_type)(**data, **opt)
    else:
        crop_border = opt.pop('crop_border', 0)
        metric = METRIC_REGISTRY.get(metric_type)(**data, crop_border=crop_border, **opt)

    return metric
