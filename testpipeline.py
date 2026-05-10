import argparse
import torch.nn.functional as F
from data.combined_dataset import CombinedDataset
from src.model import ResidualDiffusion, Trainer, UnetRes, set_seed
from models.ConvIR import build_net
import os
import os.path as osp
import cv2
import torch
from tqdm import tqdm
from metrics import calculate_metric
from utils import imwrite, tensor2img



# ==========================================
# 黑盒包装器：处理第一阶段的自适应 Padding
# ==========================================
# ==========================================
# 黑盒包装器：处理第一阶段的自适应 Padding 和 值域对齐
# ==========================================
class ConvIRWrapper(torch.nn.Module):
    def __init__(self, convir_model):
        super().__init__()
        self.model = convir_model
        self.factor = 32
        self.min_size = 256
        self.model.eval()

    @torch.no_grad()
    def forward(self, x):
        h, w = x.shape[2], x.shape[3]
        orig_h, orig_w = h, w

        # 尺寸保护：放大到最小值
        target_h = max(h, self.min_size)
        target_w = max(w, self.min_size)
        if h < self.min_size or w < self.min_size:
            x = F.interpolate(x, size=(target_h, target_w), mode='bilinear', align_corners=False)
            h, w = target_h, target_w

        # Factor 对齐 Padding (防卷积维度报错)
        H = ((h + self.factor - 1) // self.factor) * self.factor
        W = ((w + self.factor - 1) // self.factor) * self.factor
        padh = H - h
        padw = W - w
        if padh > 0 or padw > 0:
            x = F.pad(x, (0, padw, 0, padh), 'reflect')

        # 第一阶段前向推理 (取[2]获取原分辨率输出)
        pred = self.model(x)[2]

        # 裁掉 Padding，缩回原尺寸
        pred = pred[:, :, :h, :w]
        if h != orig_h or w != orig_w:
            pred = F.interpolate(pred, size=(orig_h, orig_w), mode='bilinear', align_corners=False)

        # ================= 修复关键 =================
        # 动态限幅保护：自动侦测 Dataset 的归一化值域
        if x.min() < 0:
            # 如果输入图像有负值，说明是 [-1, 1] 归一化
            return torch.clamp(pred, -1.0, 1.0)
        else:
            # 如果全是正数，说明是 [0, 1] 归一化
            return torch.clamp(pred, 0.0, 1.0)


def folder_metric_evaluation(folder_sr, folder_gt, metric_opts,
                             save_visual_dir=None, suffix=None, use_pbar=True):
    """
    对比两个文件夹中图片的指标（如 PSNR、SSIM、LPIPS），SR/GT文件名需对应。

    Args:
        folder_sr: SR 图像文件夹
        folder_gt: GT 图像文件夹
        metric_opts: dict，metrics 配置
        save_visual_dir: 若指定，则保存可视化图像
        suffix: 保存图片后缀
        use_pbar: 是否使用进度条
    """

    # 支持的图像格式
    valid_exts = ('.png', '.jpg', '.jpeg')

    # SR图像列表
    sr_names = sorted([
        f for f in os.listdir(folder_sr)
        if f.lower().endswith(valid_exts)
    ])

    # 构建 GT 字典（更高效匹配）
    gt_files = {
        osp.splitext(f)[0]: f
        for f in os.listdir(folder_gt)
        if f.lower().endswith(valid_exts)
    }

    metric_results = {name: 0.0 for name in metric_opts}

    if use_pbar:
        pbar = tqdm(total=len(sr_names), unit='img')

    count = 0

    for idx, sr_name in enumerate(sr_names):
        base_name = osp.splitext(sr_name)[0]

        # 查找对应 GT
        if base_name not in gt_files:
            print(f"[Warning] GT not found for: {base_name}")
            continue

        gt_name = gt_files[base_name]

        path_sr = osp.join(folder_sr, sr_name)
        path_gt = osp.join(folder_gt, gt_name)

        sr_img = cv2.imread(path_sr, cv2.IMREAD_COLOR)
        gt_img = cv2.imread(path_gt, cv2.IMREAD_COLOR)

        if sr_img is None or gt_img is None:
            print(f"[Warning] Failed to read: {sr_name} or {gt_name}")
            continue

        # 尺寸对齐
        if sr_img.shape != gt_img.shape:
            h = min(sr_img.shape[0], gt_img.shape[0])
            w = min(sr_img.shape[1], gt_img.shape[1])
            sr_img = cv2.resize(sr_img, (w, h), interpolation=cv2.INTER_AREA)
            gt_img = cv2.resize(gt_img, (w, h), interpolation=cv2.INTER_AREA)

        # 计算指标
        metric_data = {'img': sr_img, 'img2': gt_img}

        for metric_name, opt in metric_opts.items():
            metric_val = calculate_metric(metric_data, opt)
            metric_results[metric_name] += metric_val

        count += 1

        # 保存可视化（SR图）
        if save_visual_dir:
            os.makedirs(save_visual_dir, exist_ok=True)
            save_name = f"{base_name}{'_' + suffix if suffix else ''}.png"
            save_path = osp.join(save_visual_dir, save_name)
            imwrite(sr_img, save_path)

        if use_pbar:
            pbar.update(1)
            pbar.set_description(f"{sr_name}")

    if use_pbar:
        pbar.close()

    # 防止没有有效数据
    if count == 0:
        print("[Error] No valid image pairs found!")
        return metric_results

    # 计算平均值
    for metric in metric_results:
        metric_results[metric] /= count

    print("\n=== Metric Results ===")
    for name, val in metric_results.items():
        print(f"{name}: {val:.4f}")

    return metric_results



# ==========================================
# 主流程配置
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser()
    # 数据集路径设置
    parser.add_argument("--dataroot", type=str, default=r'D:\data\UIEB', help='测试集根目录')
    parser.add_argument("--meta", type=str, default=r'E:\code\our\other_py\pairs_UCCS.txt')
    parser.add_argument("--phase", type=str, default='test')
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument('--load_size', type=int, default=256)
    parser.add_argument('--crop_size', type=int, default=256)

    # 强制关闭随机增强，确保测试公平！
    parser.add_argument('--preprocess', type=str, default='none')
    parser.add_argument('--no_flip', type=bool, default=True)

    # 网络架构与权重路径

    parser.add_argument('--convir_data', type=str, default='ITS', choices=['ITS', 'real_haze', 'Haze4K'])
    parser.add_argument('--convir_version', default='large', type=str)

    parser.add_argument('--diff_epoch', type=int, default=9020, help='扩散模型的 epoch')
    parser.add_argument('--convir_model_path', type=str, default=r"E:\code\our\stage1\results_LSUI_3_6\model_130.pkl")
    # parser.add_argument('--convir_model_path', type=str, default=r"E:\code\P\ConvIR-main-2_xiaochufangxing\Dehazing\ITS\results_UIEB_4_2\ConvIR\Training-Results\model_480.pkl")
    # parser.add_argument('--diff_epoch', type=int, default=4420, help='扩散模型的 epoch')
    # parser.add_argument('--convir_model_path', type=str,default=r"E:\code\our\stage1\results_LSUI_3_6\model_510.pkl")
    parser.add_argument('--result_dir', type=str, default=r'E:\code\our\result2', help='最终图像保存目录')
    parser.add_argument('--gt_dir', type=str, default=r'E:\code\our\result2', help='用于计算指标的 GT 目录')

    return parser.parse_args()


def main():
    set_seed(10)
    opt = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---------------------------------------------------------
    # 1. 独立挂载：第一阶段预处理网络 (ConvIR)
    # ---------------------------------------------------------
    print("\n[1/3] 加载第一阶段模型 (ConvIR)...")
    convir_net = build_net(opt.convir_version, opt.convir_data)
    state_dict = torch.load(opt.convir_model_path, map_location=device)
    convir_net.load_state_dict(state_dict.get('model', state_dict))
    convir_net.to(device)
    preprocessor = ConvIRWrapper(convir_net)

    # ---------------------------------------------------------
    # 2. 独立挂载：第二阶段扩散网络 (Residual Diffusion)
    # ---------------------------------------------------------
    print("[2/3] 初始化第二阶段模型 (Residual Diffusion)...")
    image_size = 1024
    dataset = CombinedDataset(opt, image_size, augment_flip=False, equalizeHist=True, crop_patch=False,
                              generation=False, task='meta_info')

    condition = True
    model = UnetRes(dim=64, dim_mults=(1, 2, 4, 8), num_unet=1, condition=condition, objective='pred_res',
                    test_res_or_noise="res")
    diffusion = ResidualDiffusion(
        model, image_size=image_size, timesteps=1000, delta_end=1.4e-3, sampling_timesteps=2,
        ddim_sampling_eta=0., objective='pred_res', loss_type='l1', condition=condition,
        sum_scale=0.01, test_res_or_noise="res"
    )

    trainer = Trainer(
        diffusion, dataset, opt, train_batch_size=1, num_samples=1, train_lr=2e-4, train_num_steps=100000,
        gradient_accumulate_every=2, ema_decay=0.995, amp=False, convert_image_to="RGB",
        results_folder='E:\code\our\stage2\ckpt_single_multi', condition=condition, save_and_sample_every=1000, num_unet=1
    )

    trainer.load(opt.diff_epoch)
    trainer.set_results_folder(opt.result_dir)

    # ---------------------------------------------------------
    # 3. 执行端到端流水线并计算指标
    # ---------------------------------------------------------
    print(f"[3/3] 开始端到端联合推理，图像保存至: {opt.result_dir}")
    # 关键：通过参数将第一阶段传给第二阶段的Trainer
    trainer.test(last=True, preprocessor=preprocessor)
    # trainer.test(last=True, crop_phase='im2overlap', crop_size=1024, crop_stride=512,preprocessor=preprocessor) ## for large image test

    metric_opts = {
        'psnr': {'type': 'calculate_psnr', 'crop_border': 2, 'test_y_channel': False},
        'ssim': {'type': 'calculate_ssim', 'crop_border': 2, 'test_y_channel': False},
        'lpips': {'type': 'calculate_lpips', 'net': 'alex'},
        'uiqm': {'type': 'calculate_uiqm', 'crop_border': 2, 'test_y_channel': False},
        'uciqe': {'type': 'calculate_uciqe', 'crop_border': 2, 'test_y_channel': False},
    }
    # 生成的结果保存目录
    result_root = opt.result_dir
    # Ground Truth
    folder_gt = opt.gt_dir
    results = folder_metric_evaluation(
        folder_sr=result_root,  # 这里是 main.py 输出图像的文件夹
        folder_gt=folder_gt,
        metric_opts=metric_opts,
        save_visual_dir="",  # 如果想保存对齐可视化图像，换成路径
        suffix=None,
        use_pbar=True
    )


if __name__ == "__main__":
    main()