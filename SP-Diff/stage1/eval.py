import os
import torch
from torchvision.transforms import functional as F
import numpy as np
from utils import Adder
# 移除旧的 dataloader: from data import test_dataloader
from torch.utils.data import DataLoader
from data.combined_dataset import CombinedDataset  # 引入新数据集

from skimage.metrics import peak_signal_noise_ratio
import time
from pytorch_msssim import ssim
import torch.nn.functional as f
from skimage import img_as_ubyte
import cv2


def _eval(model, args):
    args.preprocess = 'none'  # 严禁裁剪和缩放
    args.phase = 'test'  # 切换到测试阶段，防止触发 resize
    args.no_flip = True
    # 加载模型
    state_dict = torch.load(args.test_model, map_location='cpu')
    model.load_state_dict(state_dict['model'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    # ================= 修改：使用 CombinedDataset 进行测试 =================
    task_type = 'meta_info' if args.meta is not None else None
    test_dataset = CombinedDataset(
        opt=args,
        image_size=args.crop_size,
        augment_flip=False,
        equalizeHist=True,
        crop_patch=False,
        generation=False,
        task=task_type
    )
    dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    # =========================================================================

    torch.cuda.empty_cache()
    adder = Adder()
    psnr_adder = Adder()
    ssim_adder = Adder()

    factor = 32  # 对齐因子
    min_size = 256  # 最小放大尺寸

    with torch.no_grad():
        for iter_idx, data in enumerate(dataloader):
            # ================= 修改：从字典获取数据 =================
            input_img = data['adap'].to(device)
            label_img = data['gt'].to(device)

            # 因为 dataloader 返回的 A_paths 是个 tuple/list，且包含绝对路径
            # 我们只需要提取它的文件名即可
            full_path = data['A_paths'][0]
            name = [os.path.basename(full_path)]
            # ========================================================

            orig_h, orig_w = label_img.shape[2], label_img.shape[3]
            h, w = input_img.shape[2], input_img.shape[3]

            # 小图放大到最小尺寸
            target_h = max(h, min_size)
            target_w = max(w, min_size)
            if h < min_size or w < min_size:
                input_img = f.interpolate(input_img, size=(target_h, target_w), mode='bilinear', align_corners=False)
                label_img = f.interpolate(label_img, size=(target_h, target_w), mode='bilinear', align_corners=False)
                h, w = target_h, target_w

            # factor 对齐 padding
            H = ((h + factor - 1) // factor) * factor
            W = ((w + factor - 1) // factor) * factor
            padh = H - h
            padw = W - w
            if padh > 0 or padw > 0:
                input_img = f.pad(input_img, (0, padw, 0, padh), 'reflect')
                label_img = f.pad(label_img, (0, padw, 0, padh), 'reflect')

            # 前向推理
            tm = time.time()
            pred = model(input_img)[2]
            elapsed = time.time() - tm
            adder(elapsed)

            # 去掉 padding 保证尺寸一致
            pred = pred[:, :, :h, :w]
            label_img = label_img[:, :, :h, :w]

            # 最终再缩回原始尺寸
            if h != orig_h or w != orig_w:
                pred = f.interpolate(pred, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
                label_img = f.interpolate(label_img, size=(orig_h, orig_w), mode='bilinear', align_corners=False)

            # 计算指标
            pred_clip = torch.clamp(pred, 0, 1)
            pred_numpy = pred_clip.squeeze(0).cpu().numpy()
            label_numpy = label_img.squeeze(0).cpu().numpy()

            psnr_val = 10 * torch.log10(1 / f.mse_loss(pred_clip, label_img))
            down_ratio = max(1, round(min(orig_h, orig_w) / 256))
            ssim_val = ssim(f.adaptive_avg_pool2d(pred_clip, (int(orig_h / down_ratio), int(orig_w / down_ratio))),
                            f.adaptive_avg_pool2d(label_img, (int(orig_h / down_ratio), int(orig_w / down_ratio))),
                            data_range=1, size_average=False)

            print('%d iter PSNR_dehazing: %.2f ssim: %f' % (iter_idx + 1, psnr_val, ssim_val))
            psnr_adder(psnr_val)
            ssim_adder(ssim_val)

            # 保存图片
            if args.save_image:
                save_name = os.path.join(args.result_dir, name[0])
                pred_clip += 0.5 / 255
                pred_pil = F.to_pil_image(pred_clip.squeeze(0).cpu(), 'RGB')
                pred_pil.save(save_name)

            psnr_mimo = peak_signal_noise_ratio(pred_numpy, label_numpy, data_range=1)
            print('%d iter PSNR: %.2f time: %f' % (iter_idx + 1, psnr_mimo, elapsed))

        # 打印平均指标
        print('==========================================================')
        print('The average PSNR is %.2f dB' % psnr_adder.average())
        print('The average SSIM is %.5f' % ssim_adder.average())
        print("Average time: %f" % adder.average())