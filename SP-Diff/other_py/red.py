import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ===== 1. 指定图像路径 =====
raw_path = r"D:\data\underwater\UIEB_start\TRAIN\hazy\006.png"        # 水下图像
ref_path = r"D:\data\underwater\UIEB_start\TRAIN\gt\006.png"   # 对应 GT

# 输出文件路径
save_path = "rgb_pdf_comparison.png"

# ===== 2. 读取图像 =====
raw_img = cv2.imread(raw_path)
ref_img = cv2.imread(ref_path)

if raw_img is None or ref_img is None:
    raise FileNotFoundError("图像路径错误，请检查文件是否存在")

# BGR -> RGB
raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)

# ===== 3. 拆分通道并展平 =====
raw_r = raw_img[:, :, 0].flatten()
raw_g = raw_img[:, :, 1].flatten()
raw_b = raw_img[:, :, 2].flatten()

ref_r = ref_img[:, :, 0].flatten()
ref_g = ref_img[:, :, 1].flatten()
ref_b = ref_img[:, :, 2].flatten()

# ===== 4. 绘制 KDE (PDF) =====
plt.figure(figsize=(12, 6))

# --- 水下图像 ---
plt.subplot(1, 2, 1)
sns.kdeplot(raw_r, color='r', label='R', fill=False)
sns.kdeplot(raw_g, color='g', label='G', fill=False)
sns.kdeplot(raw_b, color='b', label='B', fill=False)
plt.title("Underwater Image RGB PDF")
plt.xlabel("Pixel Intensity")
plt.ylabel("Density")
plt.legend()

# --- Ground Truth ---
plt.subplot(1, 2, 2)
sns.kdeplot(ref_r, color='r', label='R', fill=False)
sns.kdeplot(ref_g, color='g', label='G', fill=False)
sns.kdeplot(ref_b, color='b', label='B', fill=False)
plt.title("Ground Truth RGB PDF")
plt.xlabel("Pixel Intensity")
plt.ylabel("Density")
plt.legend()

plt.tight_layout()

# ===== 5. 保存图像 =====
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"结果已保存到: {save_path}")