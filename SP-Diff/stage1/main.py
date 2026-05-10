import os
import torch
import argparse
from torch.backends import cudnn
from models.ConvIR import build_net
from train import _train
from eval import _eval


def main(args):
    # CUDNN
    cudnn.benchmark = True

    if not os.path.exists('results/'):
        os.makedirs(args.model_save_dir, exist_ok=True)
    if not os.path.exists('results/' + args.model_name + '/'):
        os.makedirs('results/' + args.model_name + '/')
    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)

    model = build_net(args.version, args.data)

    if torch.cuda.is_available():
        model.cuda()

    if args.mode == 'train':
        _train(model, args)
    elif args.mode == 'test':
        _eval(model, args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # ================= 新增：适配第二阶段数据集的参数 =================
    # parser.add_argument("--dataroot", type=str, default=r'D:\data\UIEB', help='数据集根目录')
    parser.add_argument("--phase", type=str, default='test', choices=['train', 'test'])
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument('--load_size', type=int, default=256)
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--preprocess', type=str, default='crop',
                        choices=['resize_and_crop', 'crop', 'scale_width', 'scale_width_and_crop', 'none'])
    parser.add_argument('--no_flip', action='store_true', default=False)
    parser.add_argument("--meta", type=str, default=None, help='meta info txt file')
    # =================================================================

    # Directories
    parser.add_argument('--model_name', default='ConvIR', type=str)
    parser.add_argument('--data', type=str, default='ITS', choices=['ITS', 'Haze4K', 'NHR', 'GTA5', 'real_haze'])
    parser.add_argument('--version', default='large', choices=['small', 'base', 'large'], type=str)
    parser.add_argument('--mode', default='test', choices=['train', 'test'], type=str)

    # # 兼容你原先的 data_dir，让它指向 dataroot
    parser.add_argument('--data_dir', type=str, default=r'D:\data\UIEB')

    # Train parameters
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--num_epoch', type=int, default=1000)
    parser.add_argument('--print_freq', type=int, default=100)
    parser.add_argument('--num_worker', type=int, default=8)
    parser.add_argument('--save_freq', type=int, default=10)
    parser.add_argument('--valid_freq', type=int, default=1000)
    parser.add_argument('--resume', type=str, default='')

    # Test parameters
    parser.add_argument('--test_model', type=str, default=r'E:\code\our\stage1\results_LSUI_3_6\ConvIR\Training-Results\model_120.pkl')
    parser.add_argument('--save_image', type=bool, default=True, choices=[True, False])

    args = parser.parse_args()
    # 确保 data_dir 和 dataroot 同步
    args.dataroot = args.data_dir

    args.model_save_dir = os.path.join('results_LSUI_3_6/', args.model_name, 'Training-Results/')
    args.result_dir = os.path.join('results_LSUI_3_6/', args.model_name, 'images', args.data)

    if not os.path.exists(args.model_save_dir):
        os.makedirs(args.model_save_dir)

    print(args)
    main(args)