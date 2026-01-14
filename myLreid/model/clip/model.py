from collections import OrderedDict
from typing import Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# 深度卷积神经网络的残差块结构
# class Bottleneck(nn.Module):
#     expansion = 4
#
#     def __init__(self, inplanes, planes, stride=1):
#         super().__init__()
#
#         # all conv layers have stride 1. an avgpool is performed after the second convolution when stride > 1
#         self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
#         self.bn1 = nn.BatchNorm2d(planes)
#         self.relu1 = nn.ReLU(inplace=True)
#
#         self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
#         self.bn2 = nn.BatchNorm2d(planes)
#         self.relu2 = nn.ReLU(inplace=True)
#
#         self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity() # 如果步幅为1，直接做恒等变换nn.identity
#
#         self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
#         self.bn3 = nn.BatchNorm2d(planes * self.expansion)
#         self.relu3 = nn.ReLU(inplace=True)
#
#         self.downsample = None
#         self.stride = stride
#
#         if stride > 1 or inplanes != planes * Bottleneck.expansion:
#             # downsampling layer is prepended with an avgpool, and the subsequent convolution has stride 1
#             # 有序字典，按key值从小到大
#             self.downsample = nn.Sequential(OrderedDict([
#                 ("-1", nn.AvgPool2d(stride)),
#                 ("0", nn.Conv2d(inplanes, planes * self.expansion, 1, stride=1, bias=False)),
#                 ("1", nn.BatchNorm2d(planes * self.expansion))
#             ]))
#
#     def forward(self, x: torch.Tensor):
#         identity = x
#
#         # 这里clip-reid使用的是共用relu的方式 relu1,2,3都使用一个relu
#         # 共用ReLU可以减少参数数量并提高模型的学习能力，而不共用ReLU可以增加模型的灵活性和控制力
#         out = self.relu1(self.bn1(self.conv1(x)))
#         out = self.relu2(self.bn2(self.conv2(out)))
#         out = self.avgpool(out)
#         out = self.bn3(self.conv3(out))
#
#         if self.downsample is not None:
#             identity = self.downsample(x)
#
#         out += identity
#         out = self.relu3(out)
#         return out

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1):
        super().__init__()

        # all conv layers have stride 1. an avgpool is performed after the second convolution when stride > 1
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        self.stride = stride

        if stride > 1 or inplanes != planes * Bottleneck.expansion:
            # downsampling layer is prepended with an avgpool, and the subsequent convolution has stride 1
            self.downsample = nn.Sequential(OrderedDict([
                ("-1", nn.AvgPool2d(stride)),
                ("0", nn.Conv2d(inplanes, planes * self.expansion, 1, stride=1, bias=False)),
                ("1", nn.BatchNorm2d(planes * self.expansion))
            ]))

    def forward(self, x: torch.Tensor):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.avgpool(out)
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out

# 注意力池化和普通池化是两种不同的操作方法。
# 普通池化（Pooling）：普通池化操作是一种常见的降采样技术，通过在输入数据上滑动一个固定大小的窗口，并对窗口中的数值进行聚合操作来减少输入数据的尺寸。常见的池化操作包括最大池化（Max Pooling）和平均池化（Average Pooling）。普通池化操作忽略了输入数据之间的相互关系，只关注窗口内的统计信息。
# 注意力池化（Attention Pooling）：注意力池化是一种结合了注意力机制和池化操作的方法。它使用注意力权重对输入数据进行加权池化，从而更加聚焦于关注的部分。在注意力池化中，不同位置的输入数据通过计算与学习到的注意力权重相乘后的加权平均来生成池化结果。注意力权重表示了每个位置对于目标信息的重要程度，能够捕捉到输入数据之间的相关性。
# 总结而言，普通池化是通过统计信息进行降采样操作；而注意力池化是通过注意力权重进行加权池化操作，能够更好地关注重要的输入信息。注意力池化可以帮助模型更加准确地聚焦于关键的特征，适用于需要考虑输入数据之间相互关系的任务。
# 整个AttentionPool2d层的作用是对输入进行注意力池化操作，通过学习的位置编码和多头注意力机制，在保留关键信息的同时减少空间维度，得到池化后的特征表示
# 该函数用于替换resnet中的池化层
class AttentionPool2d(nn.Module):
    def __init__(self, spacial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.randn(spacial_dim + 1, embed_dim) / embed_dim ** 0.5)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x):
        x = x.reshape(x.shape[0], x.shape[1], x.shape[2] * x.shape[3]).permute(2, 0, 1)  # NCHW -> (HW)NC  #32,2048,7,7 ->49, 32, 2048
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC  50,32,2048
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x, key=x, value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False
        )

        return x


class ModifiedResNet(nn.Module):
    """
    A ResNet class that is similar to torchvision's but contains the following changes:
    - There are now 3 "stem" convolutions as opposed to 1, with an average pool instead of a max pool.
    - Performs anti-aliasing strided convolutions, where an avgpool is prepended to convolutions with stride > 1
    - The final pooling layer is a QKV attention instead of an average pool
    """

    def __init__(self, layers, output_dim, heads, input_resolution=224, width=64):
        super().__init__()
        self.output_dim = output_dim
        self.input_resolution = input_resolution

        # the 3-layer stem
        self.conv1 = nn.Conv2d(3, width // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width // 2)
        self.conv2 = nn.Conv2d(width // 2, width // 2, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width // 2)
        self.conv3 = nn.Conv2d(width // 2, width, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.avgpool = nn.AvgPool2d(2)
        self.relu = nn.ReLU(inplace=True)

        # residual layers
        self._inplanes = width  # this is a *mutable* variable used during construction
        self.layer1 = self._make_layer(width, layers[0])
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=1)
        embed_dim = width * 32  # the ResNet feature dimension
        self.attnpool = AttentionPool2d(input_resolution, embed_dim, heads, output_dim)

    def _make_layer(self, planes, blocks, stride=1):
        layers = [Bottleneck(self._inplanes, planes, stride)]

        self._inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self._inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        def stem(x):
            for conv, bn in [(self.conv1, self.bn1), (self.conv2, self.bn2), (self.conv3, self.bn3)]:
                x = self.relu(bn(conv(x)))
            x = self.avgpool(x)
            return x

        x = x.type(self.conv1.weight.dtype)
        x = stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x3 = self.layer3(x)
        x4 = self.layer4(x3)
        xproj = self.attnpool(x4)

        return x3, x4, xproj

class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)

#  GELU（Gaussian Error Linear Units）函数，1.702为近似数，减少计算
class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)

# class VisionTransformer(nn.Module):
#     def __init__(self, h_resolution: int, w_resolution: int, patch_size: int, stride_size: int, width: int, layers: int,
#                  heads: int, output_dim: int):
#         super().__init__()
#         self.h_resolution = h_resolution
#         self.w_resolution = w_resolution
#         self.output_dim = output_dim
#         self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=stride_size,
#                                bias=False)
#
#         # 通过 scale = width ** -0.5 这个缩放因子，将类别嵌入向量和位置嵌入向量缩放到与卷积层输出特征的数值范围相匹配。
#         # 这样做有助于保持数值范围的平衡，避免数值不稳定性和梯度消失/爆炸的问题，并提高模型的训练效果。
#         # 在vision transformer中并没有实验确定这个缩放因子，这个值是在transformer中使用的
#         scale = width ** -0.5
#         self.class_embedding = nn.Parameter(scale * torch.randn(width))
#         self.positional_embedding = nn.Parameter(scale * torch.randn(h_resolution * w_resolution + 1, width))
#         self.ln_pre = LayerNorm(width)
#
#         self.transformer = Transformer(width, layers, heads)
#
#         self.ln_post = LayerNorm(width)
#         self.proj = nn.Parameter(scale * torch.randn(width, output_dim))
#
#     def forward(self, x: torch.Tensor, cv_emb=None):
#         x = self.conv1(x)  # shape = [*, width, grid, grid]
#         x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
#         x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
#         x = torch.cat(
#             [self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
#              x], dim=1)  # shape = [*, grid ** 2 + 1, width]
#         if cv_emb is not None:
#             x[:, 0] = x[:, 0] + cv_emb
#         x = x + self.positional_embedding.to(x.dtype)
#         x = self.ln_pre(x)
#
#         x = x.permute(1, 0, 2)  # NLD -> LND
#
#         for i in range(0, 11):
#             x = self.transformer.resblocks[i](x)
#         x11 = x
#         x12 = self.transformer.resblocks[11](x)
#         x11 = x11.permute(1, 0, 2)  # LND -> NLD
#         x12 = x12.permute(1, 0, 2)  # LND -> NLD
#
#         x12 = self.ln_post(x12)
#
#         if self.proj is not None:
#             xproj = x12 @ self.proj
#
#         return x11, x12, xproj
def calc_mean_std(feat, eps=1e-5):
    # eps is a small value added to the variance to avoid divide-by-zero.
    size = feat.size()
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1)
    return feat_mean, feat_std


def changeNewAdvStyle(input_fea, new_styleAug_mean, new_styleAug_std, p_thred):
    if (new_styleAug_mean == 'None'):
        return input_fea

    p = np.random.uniform()
    if (p < p_thred):
        return input_fea

    feat_size = input_fea.size()
    ori_style_mean, ori_style_std = calc_mean_std(input_fea)
    normalized_fea = (input_fea - ori_style_mean.expand(feat_size)) / ori_style_std.expand(feat_size)
    styleAug_fea = normalized_fea * new_styleAug_std.expand(feat_size) + new_styleAug_mean.expand(feat_size)
    return styleAug_fea

import torch.utils.checkpoint as cp

class VisionTransformer(nn.Module):
    def __init__(self, h_resolution: int, w_resolution: int, patch_size: int, stride_size: int, width: int, layers: int,
                 heads: int, output_dim: int):
        super().__init__()
        self.h_resolution = h_resolution
        self.w_resolution = w_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=stride_size,
                               bias=False)

        # 通过 scale = width ** -0.5 这个缩放因子，将类别嵌入向量和位置嵌入向量缩放到与卷积层输出特征的数值范围相匹配。
        # 这样做有助于保持数值范围的平衡，避免数值不稳定性和梯度消失/爆炸的问题，并提高模型的训练效果。
        # 在vision transformer中并没有实验确定这个缩放因子，这个值是在transformer中使用的
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(h_resolution * w_resolution + 1, width))
        self.ln_pre = LayerNorm(width)

        self.transformer = Transformer(width, layers, heads)
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

        self.style_mean_block_list = []
        self.style_std_block_list = []

    def forward(self, x: torch.Tensor, use_style_transfer="empty", mean_std_curstep_list=None):
        global x11
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]

        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width][64, 128, 768]
        if use_style_transfer != "use":
            # 在添加类别patch之前加入扰动
            if use_style_transfer == "generate" and mean_std_curstep_list is None:
                ori_style_mean_block1, ori_style_std_block1 = calc_mean_std(x)
                self.style_mean_block_list.append(torch.nn.Parameter(ori_style_mean_block1))
                self.style_std_block_list.append(torch.nn.Parameter(ori_style_std_block1))
                self.style_mean_block_list[0].requires_grad_()
                self.style_std_block_list[0].requires_grad_()

                x_normalized_block1 = (x - self.style_mean_block_list[0].detach().expand(
                    x.size())) / self.style_std_block_list[0].detach().expand(x.size())
                x = x_normalized_block1 * self.style_std_block_list[0].expand(x.size()) + self.style_mean_block_list[0].expand(
                    x.size())

            x = torch.cat(
                [self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
                 x], dim=1)  # shape = [*, grid ** 2 + 1, width]
            x = x + self.positional_embedding.to(x.dtype)
            x = self.ln_pre(x)
            x = x.permute(1, 0, 2)  # NLD -> LND
            x = self.transformer.resblocks[0](x)
            # 为每层的输入添加扰动
            for i in range(1, 12):
                if use_style_transfer == "generate":
                    # [mean, std, currentStep]
                    # 生成对应块的扰动
                    if mean_std_curstep_list is not None and mean_std_curstep_list[2] == i:
                        x = x.permute(1, 0, 2)  # LND -> NLD
                        imagex = x[:, 1:, :]
                        classx = x[:, 0, :]
                        # 添加扰动
                        imagex = changeNewAdvStyle(imagex, mean_std_curstep_list[0], mean_std_curstep_list[1], p_thred=0)
                        self.style_mean_block_list.append(torch.nn.Parameter(mean_std_curstep_list[0]))
                        self.style_std_block_list.append(torch.nn.Parameter(mean_std_curstep_list[1]))
                        self.style_mean_block_list[i].requires_grad_()
                        self.style_std_block_list[i].requires_grad_()
                        x_normalized_block2 = (imagex - self.style_mean_block_list[i].detach().expand(
                            imagex.size())) / self.style_std_block_list[i].detach().expand(imagex.size())
                        imagex = x_normalized_block2 * self.style_std_block_list[i].expand(
                            imagex.size()) + self.style_mean_block_list[i].expand(imagex.size())

                        x = torch.cat([imagex, classx.view(classx.shape[0],1,x.shape[-1])], dim=1)
                        x = x.permute(1, 0, 2)  # NLD -> LND
                if i == 10:
                    x = cp.checkpoint(self.transformer.resblocks[10], x)
                    x11 = x.clone()
                elif i == 11:
                    x12 = cp.checkpoint(self.transformer.resblocks[11],x)
                else:
                    x = cp.checkpoint(self.transformer.resblocks[i], x)

            x11 = x11.permute(1, 0, 2)  # LND -> NLD
            x12 = x12.permute(1, 0, 2)  # LND -> NLD
            x12 = self.ln_post(x12)

            if self.proj is not None:
                xproj = x12 @ self.proj

            return x11, x12, xproj
        # use_style_transfer is use
        else:
            #assert mean_std_curstep_list[0] is list, "mean_std_curstep_list is should list include list when use_style_transfer is use"
            x = changeNewAdvStyle(x, mean_std_curstep_list[0][0], mean_std_curstep_list[0][1], p_thred=0)
            x = torch.cat(
                [self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype,
                                                                device=x.device),
                 x], dim=1)  # shape = [*, grid ** 2 + 1, width]

            x = x + self.positional_embedding.to(x.dtype)
            x = self.ln_pre(x)

            x = x.permute(1, 0, 2)  # NLD -> LND
            x = self.transformer.resblocks[0](x)

            for i in range(1, 12):
                if use_style_transfer == "use":
                    # [mean, std, currentStep]
                    # 生成对应块的扰动
                    if mean_std_curstep_list[2] == i:
                        x = x.permute(1, 0, 2)  # LND -> NLD
                        imagex = x[:, 1:, :]
                        classx = x[:, 0, :]
                        # 添加扰动
                        imagex = changeNewAdvStyle(imagex, mean_std_curstep_list[i][0], mean_std_curstep_list[i][1],
                                                   p_thred=0)
                        x = torch.cat([imagex, classx], dim=1)
                        x = x.permute(1, 0, 2)  # NLD -> LND
                if i == 10:
                    x11 = self.transformer.resblocks[10](x)
                elif i == 11:
                    x12 = self.transformer.resblocks[11](x11)
                else:
                    x = cp.checkpoint(self.transformer.resblocks[i], x)
            x11 = x11.permute(1, 0, 2)  # LND -> NLD
            x12 = x12.permute(1, 0, 2)  # LND -> NLD

            x12 = self.ln_post(x12)

            if self.proj is not None:
                x = x12 @ self.proj

            return x11, x12, x

class CLIP(nn.Module):
    def __init__(self,
                 embed_dim: int,
                 # vision
                 image_resolution: int,
                 vision_layers: Union[Tuple[int, int, int, int], int],
                 vision_width: int,
                 vision_patch_size: int,
                 vision_stride_size: int,
                 # text
                 context_length: int,
                 vocab_size: int,
                 transformer_width: int,
                 transformer_heads: int,
                 transformer_layers: int,
                 h_resolution: int,
                 w_resolution: int
                 ):
        super().__init__()

        self.context_length = context_length

        if isinstance(vision_layers, (tuple, list)):
            vision_heads = vision_width * 32 // 64
            self.visual = ModifiedResNet(
                layers=vision_layers,
                output_dim=embed_dim,
                heads=vision_heads,
                input_resolution=h_resolution * w_resolution,
                width=vision_width
            )
        else:
            vision_heads = vision_width // 64
            self.visual = VisionTransformer(
                h_resolution=h_resolution,
                w_resolution=w_resolution,
                patch_size=vision_patch_size,
                stride_size=vision_stride_size,
                width=vision_width,
                layers=vision_layers,
                heads=vision_heads,
                output_dim=embed_dim
            )

        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=self.build_attention_mask()
        )

        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)

        # 将文本特征投射到和图像张量相同维度
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        if isinstance(self.visual, ModifiedResNet):
            if self.visual.attnpool is not None:
                std = self.visual.attnpool.c_proj.in_features ** -0.5
                nn.init.normal_(self.visual.attnpool.q_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.k_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.v_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.c_proj.weight, std=std)

            for resnet_block in [self.visual.layer1, self.visual.layer2, self.visual.layer3, self.visual.layer4]:
                for name, param in resnet_block.named_parameters():
                    if name.endswith("bn3.weight"):
                        nn.init.zeros_(param)

        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    @property # 实现调用属性的方式来调用方法
    def dtype(self):
        return self.visual.conv1.weight.dtype

    def encode_image(self, image):
        return self.visual(image.type(self.dtype))

    def encode_text(self, text):
        x = self.token_embedding(text).type(self.dtype)

        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)

        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection

        return x

    def forward(self, image, text):
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)

        # normalized features
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)


        # logits_per_image是图像特征与所有文本特征之间的相似度得分，形状为[图像数量, 文本数量]。每一行表示一个图像特征与所有文本特征之间的相似度得分。        # logits_per_text是文本特征与所有图像特征之间的相似度得分，形状为[文本数量, 图像数量]。每一行表示一个文本特征与所有图像特征之间的相似度得分。
        # 这两个得分矩阵可以用于不同的任务或应用。例如，在图片搜索中，可以使用logits_per_image来计算图像与一组候选文本的相似度得分，然后根据得分对图像进行排序。
        # 而在文本搜索中，可以使用logits_per_text来计算文本与一组候选图像的相似度得分，然后根据得分对文本进行排序
        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logit_scale * text_features @ image_features.t()

        # shape = [global_batch_size, global_batch_size]
        return logits_per_image, logits_per_text


def convert_weights(model: nn.Module):
    """Convert applicable model parameters to fp16"""

    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.float()
            if l.bias is not None:
                l.bias.data = l.bias.data.float()

        if isinstance(l, nn.MultiheadAttention):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.float()

        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    attr.data = attr.data.float()

    model.apply(_convert_weights_to_fp16)


def build_model(state_dict: dict, h_resolution: int, w_resolution: int, vision_stride_size: int):
    vit = "visual.proj" in state_dict

    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len(
            [k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size
    else:  # RN50
        counts: list = [len(set(k.split(".")[2] for k in state_dict if k.startswith(f"visual.layer{b}"))) for b in
                        [1, 2, 3, 4]]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
        vision_patch_size = None
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_resolution = output_width * 32

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0]  # 77 (77,512)
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith(f"transformer.resblocks")))

    model = CLIP(
        embed_dim,
        image_resolution, vision_layers, vision_width, vision_patch_size, vision_stride_size,
        context_length, vocab_size, transformer_width, transformer_heads, transformer_layers,
        h_resolution, w_resolution
    )
    if vit:
        state_dict["visual.positional_embedding"] = resize_pos_embed(state_dict["visual.positional_embedding"],
                                                                     model.visual.positional_embedding, h_resolution,
                                                                     w_resolution)
    else:  # RN50
        state_dict["visual.attnpool.positional_embedding"] = resize_pos_embed(
            state_dict["visual.attnpool.positional_embedding"], model.visual.attnpool.positional_embedding,
            h_resolution, w_resolution)

    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]

    convert_weights(model)

    model.load_state_dict(state_dict)
    return model.eval()


import math


def resize_pos_embed(posemb, posemb_new, hight, width):
    # Rescale the grid of position embeddings when loading from state_dict. Adapted from
    # https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224
    print('Resized position embedding: %s to %s', posemb.shape, posemb_new.shape)

    ntok_new = posemb_new.shape[0]  # 129,2048

    posemb_token, posemb_grid = posemb[:1], posemb[1:]
    ntok_new -= 1

    gs_old = int(math.sqrt(len(posemb_grid)))  # 14
    print('Position embedding resize to height:{} width: {}'.format(hight, width))
    posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=(hight, width), mode='bilinear')
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, hight * width, -1)
    posemb = torch.cat([posemb_token, posemb_grid.squeeze()], dim=0)
    return posemb