import os
import sys
import argparse
from src.model import (ResidualDiffusion, Trainer, Unet, UnetRes, set_seed)
from data.combined_dataset import CombinedDataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default=r'D:\data\UIEB')
    parser.add_argument("--phase", type=str, default='train')
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument("--batch_size", type=int, default=8, help='batch size of dataloader')
    parser.add_argument('--load_size', type=int, default=268, help='scale images to this size')
    parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
    parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
    parser.add_argument('--preprocess', type=str, default='crop', help='scaling and cropping of images at load time')
    parser.add_argument('--no_flip', action='store_true', help='if specified, do not flip the images for data augmentation')
    parser.add_argument("--meta", type=str, required=True, help='choose data for training based on meta info')
    parser.add_argument("--bsize", type=int, default=2)
    parser.add_argument("--sampling_timesteps", type=int, default=10, help="Number of timesteps")
    return parser.parse_args()


if __name__ == "__main__":
    import torch
    import multiprocessing
    multiprocessing.freeze_support()  # Windows 下多进程 DataLoader 必须

    # 设置随机种子
    set_seed(10)

    # 解析参数
    opt = parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # 单 GPU
    print(f"Using device: {device}")

    save_and_sample_every = 10
    num_samples = 1
    sum_scale = 0.01
    image_size = 512
    condition = True
    train_batch_size = opt.batch_size

    results_folder = "./ckpt_single_multi"
    os.makedirs(results_folder, exist_ok=True)

    # 数据集
    dataset = CombinedDataset(
        opt, image_size, augment_flip=True, equalizeHist=True,
        crop_patch=True, generation=False, task='meta_info'
    )

    # 模型
    model = UnetRes(
        dim=64,
        dim_mults=(1, 2, 4, 8),
        num_unet=1,
        condition=condition,
        objective='pred_res',
        test_res_or_noise="res"
    ).to(device)

    diffusion = ResidualDiffusion(
        model,
        image_size=image_size,
        timesteps=1000,
        delta_end=1.4e-3,
        sampling_timesteps=opt.sampling_timesteps,
        objective='pred_res',
        loss_type='l1',
        condition=condition,
        sum_scale=sum_scale,
        test_res_or_noise="res"
    )

    trainer = Trainer(
        diffusion,
        dataset,
        opt,
        train_batch_size=train_batch_size,
        num_samples=num_samples,
        train_lr=1e-4,
        train_num_steps=5000000,  # 单降解训练
        gradient_accumulate_every=2,
        ema_decay=0.995,
        amp=False,
        convert_image_to="RGB",
        results_folder=results_folder,
        condition=condition,
        save_and_sample_every=save_and_sample_every,
        num_unet=1
    )

    # 训练
    trainer.load(9020) ### load from 50k steps single degradation training
    trainer.train()
