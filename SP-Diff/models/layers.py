import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False

        padding = kernel_size // 2
        layers = list()
        if transpose:
            padding = kernel_size // 2 -1
            layers.append(nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(
                nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        if relu:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class ResBlock(nn.Module):
    def __init__(self, in_channel, out_channel, data, filter=False):
        super(ResBlock, self).__init__()
        self.main = nn.Sequential(
            BasicConv(in_channel, out_channel, kernel_size=3, stride=1, relu=True),
            DeepPoolLayer(in_channel, out_channel, data) if filter else nn.Identity(),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        )

    def forward(self, x):
        return self.main(x) + x


class DeepPoolLayer(nn.Module):
    def __init__(self, k, k_out, data, dilation=None, kernel_size=3):
        super().__init__()
        # 单尺度：只保留 MultiShapeKernel + 一个卷积输出
        self.dyna = MultiShapeKernel(dim=k, kernel_size=kernel_size, dilation=9)
        self.conv_out = nn.Conv2d(k, k_out, 3, 1, 1, bias=False)
        self.relu = nn.GELU()

    def forward(self, x):
        y = self.dyna(x)
        y=self.relu(y)
        out = self.conv_out(x + y)  # 残差融合
        return out


class dynamic_filter(nn.Module):

    def __init__(self, inchannels, kernel_size=3, dilation=1, stride=1, group=8):
        super(dynamic_filter, self).__init__()
        self.stride = stride
        self.kernel_size = kernel_size
        self.group = group
        self.dilation = dilation

        # ------------------------------------------------------------------
        # Part 1: 动态卷积核生成模块 (保持核心逻辑，输入通道翻倍)
        # ------------------------------------------------------------------
        # 修改点: 输入通道变为 3倍 (Mean + Std + Skewness)
        self.conv = nn.Conv2d(inchannels * 3, group * kernel_size ** 2, kernel_size=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(group * kernel_size ** 2)
        self.act = nn.Tanh()

        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        self.pad = nn.ReflectionPad2d(self.dilation * (kernel_size - 1) // 2)

        # ------------------------------------------------------------------
        # Part 2: 统计特征提取工具
        # ------------------------------------------------------------------
        self.ap = nn.AdaptiveAvgPool2d((1, 1))  # Global Average Pooling

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(inchannels * 3, inchannels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(inchannels, inchannels * 2, kernel_size=1),
            nn.Sigmoid()
        )


        self.enhance_scale = nn.Parameter(torch.zeros(1, inchannels, 1, 1), requires_grad=True)


    def std_pool(self, x):
        """
        计算空间维度的标准差，捕捉全局对比度信息。
        这对水下图像尤为重要，因为水下图像通常对比度低。
        """
        return torch.std(x.view(x.size(0), x.size(1), -1), dim=2, keepdim=True).view(x.size(0), x.size(1), 1, 1)


    def get_skewness(self, x):
        """
        [新增] 计算偏度 (3rd Order)
        Skewness = E[(x - mu)^3] / sigma^3
        """
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True)
        diff = x - mean
        # 计算三阶中心矩
        moment3 = (diff ** 3).mean(dim=(2, 3), keepdim=True)
        # 归一化，加 epsilon 防止除零
        return moment3 / (std ** 3 + 1e-6)

    def forward(self, x):
        identity_input = x
        n, c, h, w = x.shape
        k_sq = self.kernel_size ** 2

        # ------------------------------------------------------------------
        # Step 1: 提取双重统计特征 (Dual-Statistic Extraction)
        # ------------------------------------------------------------------
        avg_feat = self.ap(x)  # [N, C, 1, 1]
        std_feat = self.std_pool(x)  # [N, C, 1, 1]
        skew_feat = self.get_skewness(x)  # [N, C, 1, 1] (New)

        # 拼接特征: Shape [N, 3C, 1, 1]
        filter_input = torch.cat([avg_feat, std_feat, skew_feat], dim=1)

        # ------------------------------------------------------------------
        # Step 2: 生成动态滤波器 (Dynamic Filter Generation)
        # ------------------------------------------------------------------
        low_filter = self.conv(filter_input)
        low_filter = self.bn(low_filter)
        low_filter = self.act(low_filter)  # Shape: [N, Group*K^2, 1, 1]

        # ------------------------------------------------------------------
        # Step 3: 执行动态滤波 (Dynamic Filtering)
        # ------------------------------------------------------------------
        # 1. Unfold 输入特征图
        # [N, C, H, W] -> [N, Group, C//Group, K^2, H*W]
        x_unfolded = F.unfold(self.pad(x), kernel_size=self.kernel_size, dilation=self.dilation)
        x_unfolded = x_unfolded.reshape(n, self.group, c // self.group, k_sq, -1)

        # 2. Reshape 生成的 Filter 以匹配输入
        # 原始 low_filter: [N, Group*K^2, 1, 1]
        # 目标: [N, Group, 1, K^2, 1] 以便广播乘法

        # [关键修正点]: 直接reshape成5维，去掉后面多余的 n,c1,p,q 解包
        low_filter = low_filter.view(n, self.group, k_sq, 1).unsqueeze(2)
        # 现在 low_filter 是 [N, Group, 1, K^2, 1]

        # 3. 动态卷积 (Element-wise product & Sum)
        # x_unfolded: [N, Group, C//Group, K^2, H*W]
        # low_filter: [N, Group, 1,        K^2, 1]
        # 沿 K^2 (dim=3) 求和
        low_part = torch.sum(x_unfolded * low_filter, dim=3)
        low_part = low_part.reshape(n, c, h, w)

        # ------------------------------------------------------------------
        # Step 4: 统计引导的后处理 (Statistics-Guided Post-Processing)
        # ------------------------------------------------------------------

        fusion_weights = self.fusion_conv(filter_input)  # [N, 2C, 1, 1]
        w_low, w_high = torch.chunk(fusion_weights, 2, dim=1)


        # modulated_low = low_part * (1.0 + self.enhance_scale * std_feat)

        out = (w_low * low_part) + (w_high * identity_input)

        return out


class cubic_attention(nn.Module):
    """
    Cubic Attention 模块
    功能: 并行提取水平(H)和垂直(W)方向的条带状特征，并进行自适应加权融合。
    """

    def __init__(self, dim, group=2, dilation=1, kernel=3) -> None:
        super().__init__()

        # 1. 初始化两个方向的 Spatial Strip Attention
        # H=True: 处理水平条带 (捕捉横向依赖)
        self.H_spatial_att = spatial_strip_att(dim, dilation=dilation, group=group, kernel=kernel, H=True)
        # H=False: 处理垂直条带 (捕捉纵向依赖)
        self.W_spatial_att = spatial_strip_att(dim, dilation=dilation, group=group, kernel=kernel, H=False)

        # 2. 针对不同方向的独立学习参数 (门控权重)
        # 初始化为0，使得初始状态接近平均，随着训练逐渐侧重某一方向
        self.gamma_h = nn.Parameter(torch.zeros(dim, 1, 1))
        self.gamma_w = nn.Parameter(torch.zeros(dim, 1, 1))

        # 3. 最终残差连接的缩放系数
        self.beta = nn.Parameter(torch.ones(dim, 1, 1))

    def forward(self, x):
        # 并行处理，捕捉横向和纵向的长距离依赖
        out_h = self.H_spatial_att(x)
        out_w = self.W_spatial_att(x)

        # 加权融合: 允许网络根据内容侧重某一方向
        # 例如: 水面波纹较多时，gamma_h 权重可能变大
        out = self.gamma_h * out_h + self.gamma_w * out_w

        # 最终残差连接
        return out + x * self.beta


class spatial_strip_att(nn.Module):
    """
    Spatial Strip Attention (改进版)
    改进点: 引入方向性统计感知 (Directional Statistic Perception)。
    不再使用全局 GAP，而是计算沿条带方向的 Mean 和 Std，分别用于背景校准和纹理增强。
    """

    def __init__(self, dim, kernel=3, dilation=1, group=2, H=True) -> None:
        super().__init__()
        self.H = H  # 方向标记: True(水平), False(垂直)
        self.k = kernel
        self.dilation = dilation
        self.group = group

        # --- Part 1: 基础卷积设置 ---
        pad = dilation * (kernel - 1) // 2
        # H=True -> Kernel (1, k), Pad 左右
        # H=False -> Kernel (k, 1), Pad 上下
        self.kernel_shape = (1, kernel) if H else (kernel, 1)
        self.pad = nn.ReflectionPad2d((pad, pad, 0, 0)) if H else nn.ReflectionPad2d((0, 0, pad, pad))

        # 动态卷积核生成网络
        self.conv = nn.Conv2d(dim * 3, group * kernel, kernel_size=1, stride=1, bias=False)

        # 修改点 2: 增加 BN 层 (与 SGD_Filter 保持一致)
        self.bn = nn.BatchNorm2d(group * kernel)
        self.ap = nn.AdaptiveAvgPool2d((1, 1))
        self.filter_act = nn.Tanh()

        # Kaiming 初始化 (保持一致性)
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')

        # --- Part 2: 统计感知与增强参数 (改进核心) ---

        # A. 细节增强系数 (针对动态卷积输出)
        # 利用 Std (对比度) 增强高频纹理
        # self.enhance_scale = nn.Parameter(torch.zeros(dim, 1, 1), requires_grad=True)
        #
        # # B. 背景校准系数 (针对 Identity 分支)
        # # 利用 Mean (亮度) 调整背景保留程度
        # self.bias_scale = nn.Parameter(torch.zeros(dim, 1, 1), requires_grad=True)

        # C. 分支融合权重
        # self.alpha_detail = nn.Parameter(torch.ones(dim, 1, 1), requires_grad=True)
        # self.beta_identity = nn.Parameter(torch.ones(dim, 1, 1), requires_grad=True)
        self.strip_gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, stride=1, bias=True),
            nn.ReLU(),
            nn.Conv2d(dim , dim * 2, kernel_size=1, stride=1, bias=True),
            nn.Sigmoid(),

        )

    def std_pool(self, x):
        """
        [新增] 计算空间维度的标准差，捕捉全局对比度信息。
        用于动态卷积核生成的输入。
        """
        return torch.std(x.view(x.size(0), x.size(1), -1), dim=2, keepdim=True).view(x.size(0), x.size(1), 1, 1)

    def get_skewness(self, x):
        """
        [新增] 计算偏度 (3rd Order)
        用于动态卷积核生成，捕捉全局色彩非对称性。
        """
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True)
        diff = x - mean
        moment3 = (diff ** 3).mean(dim=(2, 3), keepdim=True)
        return moment3 / (std ** 3 + 1e-6)

    def get_strip_stats(self, x):
        """
        计算沿着条带方向的统计特征。
        """
        if self.H:
            # 水平条带卷积 (Kernel 1xK): 我们关注每一行的统计特性
            # 沿 Width 维度压缩 -> [N, C, H, 1]
            strip_mean = torch.mean(x, dim=3, keepdim=True)
            strip_std = torch.std(x, dim=3, keepdim=True)
        else:
            # 垂直条带卷积 (Kernel Kx1): 我们关注每一列的统计特性
            # 沿 Height 维度压缩 -> [N, C, 1, W]
            strip_mean = torch.mean(x, dim=2, keepdim=True)
            strip_std = torch.std(x, dim=2, keepdim=True)

        return strip_mean, strip_std

    def forward(self, x):
        n, c, h, w = x.shape
        identity_input = x.clone()

        # ------------------------------------------------------------------
        # Step 1: 动态卷积 (Dynamic Strip Convolution)
        # ------------------------------------------------------------------
        # 生成 Filter 权重

        avg_feat = self.ap(x)  # [N, C, 1, 1]
        std_feat = self.std_pool(x)  # [N, C, 1, 1]
        skew_feat = self.get_skewness(x)  # [N, C, 1, 1] (New)

        # 1.2 拼接特征 -> [N, 3C, 1, 1]
        filter_input = torch.cat([avg_feat, std_feat, skew_feat], dim=1)

        # 1.3 生成 Filter 权重
        filter_weight = self.conv(filter_input)  # [N, Group*K, 1, 1]
        filter_weight = self.bn(filter_weight)  # 加入 BN

        # Unfold 输入特征
        x_unfolded = F.unfold(self.pad(x), kernel_size=self.kernel_shape, dilation=self.dilation)
        x_unfolded = x_unfolded.reshape(n, self.group, c // self.group, self.k, h * w)

        # Reshape Filter 以匹配 Unfold 后的形状
        # [N, Group*K, 1, 1] -> [N, Group, 1, K, 1]
        filter_weight = filter_weight.reshape(n, self.group, self.k, 1).unsqueeze(2)
        filter_weight = self.filter_act(filter_weight)

        # 执行卷积: Element-wise Mul & Sum
        out_conv = torch.sum(x_unfolded * filter_weight, dim=3).reshape(n, c, h, w)

        # ------------------------------------------------------------------
        # Step 2: 统计引导的条带增强 (Strip-wise Modulation)
        # ------------------------------------------------------------------

        # 1. 获取方向性统计特征
        # strip_std 反映了该行/列的纹理丰富度
        # strip_mean 反映了该行/列的整体亮度
        strip_mean, strip_std = self.get_strip_stats(identity_input)

        strip_cond = torch.cat([strip_mean, strip_std], dim=1)  # [N,2C,H,1] or [N,2C,1,W]
        g = self.strip_gate(strip_cond)
        w_low, w_high = torch.chunk(g, 2, dim=1)

        final_out = w_low * out_conv + w_high * identity_input

        return final_out




class MultiShapeKernel(nn.Module):
    """
        修改后的 MultiShapeKernel:
        差异点：不再是简单的相加 (x1+x2)，而是使用注意力机制进行选择性融合。
        这能更好地在“纹理细节(Square)”和“结构轮廓(Strip)”之间做权衡。
        """

    def __init__(self, dim, kernel_size=3, dilation=1, group=8):
        super(MultiShapeKernel, self).__init__()

        # 使用修改后的类
        self.square_att = dynamic_filter(inchannels=dim, dilation=dilation, group=group,
                                                     kernel_size=kernel_size)
        self.strip_att = cubic_attention(dim, group=group, dilation=dilation, kernel=kernel_size)

        # 修改点: 增加融合注意力层
        # self.fusion_conv = nn.Sequential(
        #     nn.Conv2d(dim * 2, dim, kernel_size=1, stride=1, bias=True),
        #     nn.BatchNorm2d(dim),
        #     nn.Sigmoid()
        # )

    def forward(self, x):
        # 获取两种不同感受野的特征
        x_strip = self.strip_att(x)  # 侧重长条结构
        x_square = self.square_att(x)  # 侧重局部纹理/对比度

        # 修改点: 动态计算融合权重
        # 将两个特征拼接，计算出一个掩码 map
        # fusion_map = self.fusion_conv(torch.cat([x_strip, x_square], dim=1))

        # 加权融合:
        # fusion_map 接近 1 时信任 strip 特征，接近 0 时信任 square 特征
        out =  x_strip + x_square


        return out


