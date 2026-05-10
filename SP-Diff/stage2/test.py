import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import sys
import argparse
from data.combined_dataset import CombinedDataset
from src.model import (ResidualDiffusion,Trainer, Unet, UnetRes,set_seed)
def parsr_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default='./MillionIRData/Test')
    parser.add_argument("--phase", type=str, default='test')
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument('--load_size', type=int, default=256, help='scale images to this size') #568
    parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
    parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
    parser.add_argument('--preprocess', type=str, default='none', help='scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | none]')
    parser.add_argument('--no_flip', type=bool, default=True, help='if specified, do not flip the images for data augmentation')
    parser.add_argument("--meta", type=str, default=None, help='choose data for training based on meta info')
    parser.add_argument("--bsize", type=int, default=2)
    opt = parser.parse_args()
    return opt

sys.stdout.flush()
set_seed(10)

save_and_sample_every = 1000

train_num_steps = 100000

condition = True

train_batch_size = 1
num_samples = 1
image_size = 1024


opt = parsr_args()

results_folder = 'ckpt_single_multi'

## For our testset
dataset = CombinedDataset(opt, image_size, augment_flip=False, equalizeHist=True, crop_patch=False, generation=False, task='meta_info')

## For your own data
# dataset = CombinedDataset(opt, image_size, augment_flip=False, equalizeHist=True, crop_patch=False, generation=False, task=None)

num_unet = 1
objective = 'pred_res'
test_res_or_noise = "res"
# sampling_timesteps = 3 ## systhesis
sampling_timesteps = 4 ## real-world
sum_scale = 0.01
ddim_sampling_eta = 0.
delta_end = 1.4e-3

model = UnetRes(
    dim=64,
    dim_mults=(1, 2, 4, 8),
    num_unet=num_unet,
    condition=condition,
    objective=objective,
    test_res_or_noise = test_res_or_noise
)
diffusion = ResidualDiffusion(
    model,
    image_size=image_size,
    timesteps=1000,           # number of steps
    delta_end = delta_end,
    sampling_timesteps=sampling_timesteps,
    ddim_sampling_eta=ddim_sampling_eta,
    objective=objective,
    loss_type='l1',            # L1 or L2
    condition=condition,
    sum_scale=sum_scale,
    test_res_or_noise = test_res_or_noise,
)

trainer = Trainer(
    diffusion,
    dataset,
    opt,
    train_batch_size=train_batch_size,
    num_samples=num_samples,
    train_lr=2e-4,
    train_num_steps=train_num_steps,         # total training steps
    gradient_accumulate_every=2,    # gradient accumulation steps
    ema_decay=0.995,                # exponential moving average decay
    amp=False,                        # turn on mixed precision
    convert_image_to="RGB",
    results_folder = results_folder,
    condition=condition,
    save_and_sample_every=save_and_sample_every,
    num_unet=num_unet,
)

# test
if not trainer.accelerator.is_local_main_process:
    pass
else:
    i=9020
    trainer.load(i)
    print(i)
    trainer.set_results_folder(r'D:\data\UIEB\10UIEB\results')
    # trainer.test(last=True, crop_phase='weight', crop_size=1024, crop_stride=512)
    # trainer.test(last=True, crop_phase='im2overlap', crop_size=1024, crop_stride=512) ## for large image test
    trainer.test(last=True) ## for no crop test

    # == = Metric   4340
    # Results == =
    # psnr: 26.7928
    # ssim: 0.9583
    # lpips: 0.1100
    # uiqm: 4.2203
    # uciqe: 0.5969

    #=== Metric Results ===
    # psnr: 27.0072
    # ssim: 0.9584
    # lpips: 0.1151
    # uiqm: 4.2069
    # uciqe: 0.5984
    # == = Metric
    # Results == =
    # psnr: 28.2398
    # ssim: 0.9655
    # lpips: 0.0989
    # uiqm: 4.2351
    # uciqe: 0.5974
    # 135310


import os
import subprocess
import os
import os.path as osp
import cv2
import torch
from tqdm import tqdm
from metrics import calculate_metric
from datetime import datetime
from utils import imwrite, tensor2img
import shutil
#
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# os.environ["OMP_NUM_THREADS"] = "1"

def folder_metric_evaluation(folder_sr, folder_gt, metric_opts, save_visual_dir=None, suffix=None, use_pbar=True):
    """
    对比两个文件夹中图片的指标（如 PSNR、SSIM、LPIPS），SR/GT文件名需对应。
    - folder_sr: SR 图像文件夹（如 .png）
    - folder_gt: GT 图像文件夹（如 .jpg）
    - metric_opts: dict，metrics 配置（参考 val['metrics']）
    - save_visual_dir: 若指定，则保存可视化图像
    - suffix: SR 图像命名是否需要附加后缀（如 `_wfdiff.png`）
    """
    sr_names = sorted([f for f in os.listdir(folder_sr) if f.lower().endswith(('.png', '.jpg'))])
    metric_results = {name: 0.0 for name in metric_opts}

    if use_pbar:
        pbar = tqdm(total=len(sr_names), unit='img')
    count = 0
    for idx, sr_name in enumerate(sr_names):
        base_name = osp.splitext(sr_name)[0]
        gt_name = base_name + ".PNG"  # 如果GT图像是jpg
        path_sr = osp.join(folder_sr, sr_name)
        path_gt = osp.join(folder_gt, gt_name)
        count += 1
        if not osp.exists(path_gt):
            print(f"[Warning] Ground-truth image not found: {gt_name}")
            continue

        sr_img = cv2.imread(path_sr, cv2.IMREAD_COLOR)
        gt_img = cv2.imread(path_gt, cv2.IMREAD_COLOR)

        if sr_img is None or gt_img is None:
            print(f"[Warning] Failed to read image: {sr_name} or {gt_name}")
            continue

        if sr_img.shape != gt_img.shape:
            h = min(sr_img.shape[0], gt_img.shape[0])
            w = min(sr_img.shape[1], gt_img.shape[1])
            sr_img = cv2.resize(sr_img, (w, h), interpolation=cv2.INTER_AREA)
            gt_img = cv2.resize(gt_img, (w, h), interpolation=cv2.INTER_AREA)

        metric_data = {'img': sr_img, 'img2': gt_img}

        for metric_name, opt in metric_opts.items():
            metric_val = calculate_metric(metric_data, opt)
            metric_results[metric_name] += metric_val

        if save_visual_dir:
            os.makedirs(save_visual_dir, exist_ok=True)
            save_path = osp.join(save_visual_dir, f"{base_name}{'_' + suffix if suffix else ''}.png")
            imwrite(sr_img, save_path)

        if use_pbar:
            pbar.update(1)
            pbar.set_description(f"Processing {sr_name}")

    if use_pbar:
        pbar.close()

    # 平均值
    if count == 0:
        print("[Error] No valid image pairs found for evaluation!")
        return metric_results

    for metric in metric_results:
        metric_results[metric] /= count

    print("\n=== Metric Results ===")
    for name, val in metric_results.items():
        print(f"{name}: {val:.4f}")

    return metric_results

metric_opts = {
            'psnr': {'type': 'calculate_psnr', 'crop_border': 2, 'test_y_channel': True},
            'ssim': {'type': 'calculate_ssim', 'crop_border': 2, 'test_y_channel': True},
            'lpips': {'type': 'calculate_lpips', 'net': 'alex'},
            'uiqm': {'type': 'calculate_uiqm','crop_border': 2, 'test_y_channel': True},
            'uciqe': {'type': 'calculate_uciqe','crop_border': 2, 'test_y_channel': True},
        }
# 生成的结果保存目录
result_root = r"D:\data\UIEB\10UIEB"

# Ground Truth
folder_gt = r"D:\data\UIEB\10UIEB\GT"
results = folder_metric_evaluation(
            folder_sr=result_root,  # 这里是 main.py 输出图像的文件夹
            folder_gt=folder_gt,
            metric_opts=metric_opts,
            save_visual_dir="",  # 如果想保存对齐可视化图像，换成路径
            suffix=None,
            use_pbar=True
        )
print(i)