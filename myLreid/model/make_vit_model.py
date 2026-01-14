import torch
import torch.nn as nn
import numpy as np
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from .clip import clip
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

_tokenizer = _Tokenizer()


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        # 使用Kaiming正态分布初始化当前线性层的权重。这是一种适用于激活函数为ReLU的权重初始化方法，
        # 其中 a 是ReLU的负斜率，mode 是计算fan-out的方式。
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        # 将当前线性层的偏置初始化为常数值0。
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        # 卷积层是处理输入数据的，所以初始化时考虑输入维度，即fan_in模式
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)  # 缩放比例，初始值为1
            nn.init.constant_(m.bias, 0.0)  # 偏移比例，初始值为0


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class BuildTransformer(nn.Module):
    def __init__(self, num_classes, cfg):
        super(BuildTransformer, self).__init__()
        self.model_name = cfg.MODEL_NAME
        self.neck = cfg.MODEL_NECK
        self.neck_feat = cfg.TEST_NECK_FEAT
        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
            self.in_planes_proj = 512
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024
        self.num_classes = num_classes
        self.sie_coe = cfg.MODEL_SIE_COE

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)
        self.classifier_proj = nn.Linear(self.in_planes_proj, self.num_classes, bias=False)
        self.classifier_proj.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        self.bottleneck_proj = nn.BatchNorm1d(self.in_planes_proj)
        self.bottleneck_proj.bias.requires_grad_(False)
        self.bottleneck_proj.apply(weights_init_kaiming)

        self.h_resolution = int((cfg.INPUT_SIZE_TRAIN[0] - 16) // cfg.MODEL_STRIDE_SIZE[0] + 1)
        self.w_resolution = int((cfg.INPUT_SIZE_TRAIN[1] - 16) // cfg.MODEL_STRIDE_SIZE[1] + 1)
        self.vision_stride_size = cfg.MODEL_STRIDE_SIZE[0]
        clip_model = load_clip_to_cpu(self.model_name, self.h_resolution, self.w_resolution, self.vision_stride_size)
        clip_model.to("cuda")

        self.image_encoder = clip_model.visual


    def forward(self, x, label=None, cam_label=None):
        if self.model_name == 'RN50':
            image_features_last, image_features, image_features_proj = self.image_encoder(x)  # B,512  B,128,512
            img_feature_last = nn.functional.avg_pool2d(image_features_last, image_features_last.shape[2:4]).view(
                x.shape[0], -1)
            img_feature = nn.functional.avg_pool2d(image_features, image_features.shape[2:4]).view(x.shape[0], -1)
            img_feature_proj = image_features_proj[0]

        elif self.model_name == 'ViT-B-16':
            # if cam_label is not None:
            #     if all(element == 0 for element in cam_label) is False:
            #         cv_embed = self.sie_coe * self.cv_embed[cam_label]
            # else:
            cv_embed = None
            image_features_last, image_features, image_features_proj = self.image_encoder(x,
                                                                                          cv_embed)  # B,512  B,128,512
            img_feature_last = image_features_last[:, 0]
            img_feature = image_features[:, 0]
            img_feature_proj = image_features_proj[:, 0]

        feat = self.bottleneck(img_feature)
        feat_proj = self.bottleneck_proj(img_feature_proj)

        if self.training:
            cls_score = self.classifier(feat)
            cls_score_proj = self.classifier_proj(feat_proj)
            return [cls_score, cls_score_proj], [img_feature_last, img_feature, img_feature_proj]

        else:
            if self.neck_feat == 'after':
                # print("Test with feature after BN")
                return torch.cat([feat, feat_proj], dim=1)
            else:
                return torch.cat([img_feature, img_feature_proj], dim=1)


    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))


    def continue_load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            if "image_encoder" in i:
                self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def continue_load_rn_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            if "image_encoder" in i:
                self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))


def make_model(cfg, num_class):
    model = BuildTransformer(num_class, cfg)
    return model


def load_clip_to_cpu(backbone_name, h_resolution, w_resolution, vision_stride_size):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict(), h_resolution, w_resolution, vision_stride_size)

    return model
