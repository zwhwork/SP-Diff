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

# ================= 新增：性能计算所需要的包 =================
import time

try:
    from thop import profile
    from thop import clever_format
except ImportError:
    print("请先安装 thop 库: pip install thop")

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
# ==========================================================

# ... [保留你原有的 ConvIRWrapper 和 folder_metric_evaluation 等函数] ...


# ==========================================
# 性能评估工具函数 (新增)
# ==========================================
def measure_model_performance(model, inputs, device, model_name="Model"):
    """
    计算模型的 Params, FLOPs, 和 单次推理时间(Times)
    """
    model.eval()
    model.to(device)

    print(f"\n[{model_name}] 开始评估...")

    # 1. 计算参数量 (Params)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[{model_name}] Parameters: {total_params / 1e6:.3f} M")

    # 2. 计算计算量 (FLOPs) - 使用 thop
    try:
        macs, params_thop = profile(model, inputs=inputs, verbose=False)
        macs_str, params_str = clever_format([macs, params_thop], "%.3f")
        print(f"[{model_name}] FLOPs (MACs): {macs_str}")
    except Exception as e:
        macs = 0
        print(f"[{model_name}] thop 计算 FLOPs 失败: {e}")

    # 3. 计算推理时间 (Times) - 使用 CUDA 事件高精度计时
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    # 预热 (Warm-up) - 消除初始化带来的延迟
    with torch.no_grad():
        for _ in range(5):
            _ = model(*inputs)

    # 正式测量
    timings = []
    num_iterations = 30
    with torch.no_grad():
        for _ in range(num_iterations):
            starter.record()
            _ = model(*inputs)
            ender.record()
            # 同步等待 GPU 完成
            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender)  # 单位: 毫秒 (ms)
            timings.append(curr_time)

    avg_time = sum(timings) / num_iterations
    print(f"[{model_name}] Avg Forward Time: {avg_time:.2f} ms")

    return total_params, macs, avg_time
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
    # parser.add_argument('--convir_model_path', type=str, default=r"E:\code\our\stage1\results_LSUI_3_6\model_130.pkl")
    parser.add_argument('--convir_model_path', type=str, default=r"E:\code\our\stage1\results_LSUI_3_6\model_130.pkl")
    # parser.add_argument('--diff_epoch', type=int, default=4420, help='扩散模型的 epoch')
    # parser.add_argument('--convir_model_path', type=str,default=r"E:\code\our\stage1\results_LSUI_3_6\model_510.pkl")
    parser.add_argument('--result_dir', type=str, default=r'E:\code\our\result2', help='最终图像保存目录')
    parser.add_argument('--gt_dir', type=str, default=r'E:\code\our\result2', help='用于计算指标的 GT 目录')

    return parser.parse_args()


# 针对 UnetRes 输入格式特殊的包装器
class UnetResProfilerWrapper(torch.nn.Module):
    def __init__(self, unet_res):
        super().__init__()
        self.unet_res = unet_res

    def forward(self, x, t1, t2):
        # 将 t1, t2 重新打包回 list 给 UnetRes
        return self.unet_res(x, [t1, t2])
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

# ==========================================
# 完整的 main 函数
# ==========================================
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
        model, image_size=image_size, timesteps=1000, delta_end=1.4e-3, sampling_timesteps=4,
        ddim_sampling_eta=0., objective='pred_res', loss_type='l1', condition=condition,
        sum_scale=0.01, test_res_or_noise="res"
    )

    trainer = Trainer(
        diffusion, dataset, opt, train_batch_size=1, num_samples=1, train_lr=2e-4, train_num_steps=100000,
        gradient_accumulate_every=2, ema_decay=0.995, amp=False, convert_image_to="RGB",
        results_folder='E:\code\our\stage2\ckpt_single_multi', condition=condition, save_and_sample_every=1000,
        num_unet=1
    )

    trainer.load(opt.diff_epoch)
    trainer.set_results_folder(opt.result_dir)

    # ---------------------------------------------------------
    # 插入测速与参数量评估代码
    # ---------------------------------------------------------
    # 测试分辨率（你可以在这里改成 256, 512 或 1024 等常见分辨率进行标准测试）
    test_h, test_w = opt.load_size, opt.load_size

    # 1. 评估阶段一：ConvIR
    dummy_input_convir = torch.randn(1, 3, test_h, test_w).to(device)
    measure_model_performance(
        model=preprocessor.model,
        inputs=(dummy_input_convir,),
        device=device,
        model_name=f"Stage 1 - ConvIR ({test_h}x{test_w})"
    )

    # 2. 评估阶段二：UnetRes (扩散模型单步)
    # 因为 condition=True，输入由原本的图像和条件图像拼接在一起 (3+3=6通道)
    dummy_input_unet = torch.randn(1, 6, test_h, test_w).to(device)
    # 模拟扩散模型输入的时间步
    dummy_t1 = torch.tensor([0.5]).to(device)
    dummy_t2 = torch.tensor([0.02]).to(device)

    unet_wrapper = UnetResProfilerWrapper(model)
    _, macs_unet, time_unet = measure_model_performance(
        model=unet_wrapper,
        inputs=(dummy_input_unet, dummy_t1, dummy_t2),
        device=device,
        model_name=f"Stage 2 - UnetRes Single Step ({test_h}x{test_w})"
    )

    # 计算第二阶段扩散采样的总代价
    sampling_steps = diffusion.sampling_timesteps  # 默认是2
    print(f"\n[Stage 2 - Total Diffusion Sampling ({sampling_steps} steps)]")
    print(f"Total FLOPs (est.): {macs_unet * sampling_steps / 1e9:.3f} G")
    print(f"Total Time  (est.): {time_unet * sampling_steps:.2f} ms")
    print("==============================================================\n")

    # ---------------------------------------------------------
    # 3. 执行端到端流水线并计算指标
    # ---------------------------------------------------------
    print(f"[3/3] 开始端到端联合推理，图像保存至: {opt.result_dir}")
    trainer.test(last=True, preprocessor=preprocessor)

    metric_opts = {
        'psnr': {'type': 'calculate_psnr', 'crop_border': 2, 'test_y_channel': False},
        'ssim': {'type': 'calculate_ssim', 'crop_border': 2, 'test_y_channel': False},
        'lpips': {'type': 'calculate_lpips', 'net': 'alex'},
        'uiqm': {'type': 'calculate_uiqm', 'crop_border': 2, 'test_y_channel': False},
        'uciqe': {'type': 'calculate_uciqe', 'crop_border': 2, 'test_y_channel': False},
    }

    result_root = opt.result_dir
    folder_gt = opt.gt_dir

    results = folder_metric_evaluation(
        folder_sr=result_root,
        folder_gt=folder_gt,
        metric_opts=metric_opts,
        save_visual_dir="",
        suffix=None,
        use_pbar=True
    )


if __name__ == "__main__":
    main()


    # Underwater images are commonly degraded by wavelength-selective absorption and anisotropic scat
    # tering, resulting in severe color distortion, contrast attenuation, and loss of high-frequency structural
    # details. Existing enhancement methods usually formulate color correction and texture restoration as a
    # single end-to-end mapping. However, the coupled nature of underwater degradations makes it difficult
    # for a single-stage model to simultaneously suppress scattering-induced turbidity and recover fine
    # grained structures, often leading to over-smoothed textures, amplified noise, or residual chromatic
    # artifacts. To address these challenges, this paper proposes a statistical-physical prior-guided cascaded
    # residual diffusion framework, termed SP-Diff, for underwater image enhancement. In the first stage,
    # Global Prior Calibration (GPC) introduces a Skewness-Aware Multi-Shape Modulation (SAMM)
    # module to exploit high-order statistical priors and multi-shape dynamic filtering for modeling asym
    # metric spectral attenuation and spatially anisotropic scattering. This stage produces a color-balanced
    # low-frequency prior that provides a stable physical foundation for subsequent restoration. In the
    # second stage, High-Frequency Residual Diffusion (HFRD) injects the calibrated prior as deterministic
    # spatial guidance into a residual diffusion process, where Degradation-Adaptive Time Modulation
    # (DATM) adaptively modulates the reverse sampling trajectory to recover fine structural details.
    # Extensive experiments on multiple benchmark and real-world underwater datasets demonstrate that
    # SP-Diffachieves competitive restoration performance, producing visually natural color correction and
    # preserving fine-grained textures under diverse underwater degradation conditions.