import functools

import torch
import torch.nn as nn
import numpy as np
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from myLreid.loss.make_loss import make_loss
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
_tokenizer = _Tokenizer()

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts): 
        x = prompts + self.positional_embedding.type(self.dtype) 
        x = x.permute(1, 0, 2)  # NLD -> LND 
        x = self.transformer(x) 
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype) 

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection 
        return x

epsilon_list = [0.8, 0.08, 0.008]

START_EPS = 16/255



def fgsm_attack(init_input, epsilon, data_grad, mean=False):

    if mean is False:
        init_input = init_input + torch.empty_like(init_input).uniform_(START_EPS, START_EPS)

    sign_data_grad = data_grad.sign()
    adv_input = init_input + epsilon*sign_data_grad
    return adv_input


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

def calc_mean_std(feat, eps=1e-5):
    # eps is a small value added to the variance to avoid divide-by-zero.
    size = feat.size()
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std



def Style_Extraction(model, input, target, cfg, num_classes=500):

    adv_style_mean_std_list = []
    model.image_encoder.style_std_block_list = []
    model.image_encoder.style_mean_block_list = []

    for i in range(0, 12):
        loss_func, _ = make_loss(cfg, num_classes=num_classes)
        if i == 0:
            score, feat, _, _ = model(input, use_style_transfer="generate")
        else:
            current_style_mean_std_list = adv_style_mean_std_list[i-1].copy()
            current_style_mean_std_list.append(i)
            score, feat, _, _ = model(input, use_style_transfer="generate", adv_style_mean_std_list=current_style_mean_std_list)
        loss = loss_func(score, feat, target)


        model.zero_grad()
        model.train()
        loss.backward()

        grad_ori_style_mean_block = model.image_encoder.style_mean_block_list[i].grad.detach()
        grad_ori_style_std_block = model.image_encoder.style_std_block_list[i].grad.detach()

        index = torch.randint(0, len(epsilon_list), (1,))[0]
        epsilon = epsilon_list[index]

        # if i == 0:
        #     adv_style_mean_block = grad_ori_style_mean_block + torch.empty_like(grad_ori_style_mean_block).uniform_(0, 0)
        #     adv_style_std_block = grad_ori_style_mean_block + torch.empty_like(grad_ori_style_mean_block).uniform_(START_EPS, START_EPS)
        # else:
        # from IPython import  embed
        # embed()
        adv_style_mean_block = fgsm_attack(model.image_encoder.style_mean_block_list[i], epsilon, grad_ori_style_mean_block[i], mean=True)
        adv_style_std_block = fgsm_attack(model.image_encoder.style_std_block_list[i], epsilon, grad_ori_style_std_block[i])

        adv_style_mean_std_one = [adv_style_mean_block, adv_style_std_block]
        adv_style_mean_std_list.append(adv_style_mean_std_one)

    return adv_style_mean_std_list


class build_transformer(nn.Module):
    def __init__(self, num_classes, cfg):
        super(build_transformer, self).__init__()
        self.model_name = cfg.MODEL_NAME
        self.neck = cfg.MODEL_NECK
        self.neck_feat = cfg.TEST_NECK_FEAT
        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
            self.in_planes_proj = 512
        if self.model_name == 'ViT-L-14':
            self.in_planes = 1024
            self.in_planes_proj = 768
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024
        self.num_classes = num_classes
        # 原始特征分类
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

        # 扰动特征分类
        self.classifier_style = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier_style.apply(weights_init_classifier)
        self.classifier_style_proj = nn.Linear(self.in_planes_proj, self.num_classes, bias=False)
        self.classifier_style_proj.apply(weights_init_classifier)

        self.bottleneck_style = nn.BatchNorm1d(self.in_planes)
        self.bottleneck_style.bias.requires_grad_(False)
        self.bottleneck_style.apply(weights_init_kaiming)
        self.bottleneck_style_proj = nn.BatchNorm1d(self.in_planes_proj)
        self.bottleneck_style_proj.bias.requires_grad_(False)
        self.bottleneck_style_proj.apply(weights_init_kaiming)

        self.h_resolution = int((cfg.INPUT_SIZE_TRAIN[0]-16)//cfg.MODEL_STRIDE_SIZE[0] + 1)
        self.w_resolution = int((cfg.INPUT_SIZE_TRAIN[1]-16)//cfg.MODEL_STRIDE_SIZE[1] + 1)
        self.vision_stride_size = cfg.MODEL_STRIDE_SIZE[0]
        clip_model = load_clip_to_cpu(self.model_name, self.h_resolution, self.w_resolution, self.vision_stride_size)
        clip_model.to("cuda")

        self.image_encoder = clip_model.visual

        dataset_name = "person"
        self.prompt_learner = PromptLearner(num_classes, dataset_name, clip_model.dtype, clip_model.token_embedding)
        self.text_encoder = TextEncoder(clip_model)

    def forward(self, x=None, label=None, get_image=False, get_text=False, cam_label=None, view_label=None,
                oldfeat=None, adv_style_mean_std_list=None, use_style_transfer="empty"):
        if get_text == True:
            prompts = self.prompt_learner(label) 
            text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
            return text_features

        if get_image == True:
            image_features_last, image_features, image_features_proj = self.image_encoder(x) 
            if self.model_name == 'RN50':
                return image_features_proj[0]
            elif self.model_name == 'ViT-B-16':
                return image_features_proj[:,0]
            elif self.model_name == 'ViT-L-14':
                return image_features_proj[:,0]
        
        if self.model_name == 'RN50':
            image_features_last, image_features, image_features_proj = self.image_encoder(x) 
            img_feature_last = nn.functional.avg_pool2d(image_features_last, image_features_last.shape[2:4]).view(x.shape[0], -1) 
            img_feature = nn.functional.avg_pool2d(image_features, image_features.shape[2:4]).view(x.shape[0], -1) 
            img_feature_proj = image_features_proj[0]

        elif self.model_name == 'ViT-B-16':
            image_features_last, image_features, image_features_proj = self.image_encoder(x,use_style_transfer=use_style_transfer if use_style_transfer != "use" else "empty",
                                                                                          mean_std_curstep_list=adv_style_mean_std_list)
            img_feature_last = image_features_last[:, 0]
            img_feature = image_features[:, 0]
            img_feature_proj = image_features_proj[:, 0]
        elif self.model_name == 'ViT-L-14':
            image_features_last, image_features, image_features_proj = self.image_encoder(x,use_style_transfer=use_style_transfer if use_style_transfer != "use" else "empty",
                                                                                          mean_std_curstep_list=adv_style_mean_std_list)
            img_feature_last = image_features_last[:, 0]
            img_feature = image_features[:, 0]
            img_feature_proj = image_features_proj[:, 0]

        feat = self.bottleneck(img_feature)
        feat_proj = self.bottleneck_proj(img_feature_proj)

        if use_style_transfer == "use":
            new_style_image_features_last, new_style_image_features, new_style_image_features_proj = self.image_encoder(x, use_style_transfer=use_style_transfer,
                                   mean_std_curstep_list=adv_style_mean_std_list)  # B,512  B,128,512

            new_style_img_feature_last = new_style_image_features_last[:, 0]
            new_style_img_feature = new_style_image_features[:, 0]
            new_style_img_feature_proj = new_style_image_features_proj[:, 0]
            new_style_feat = self.bottleneck(new_style_img_feature)
            new_style_feat_proj = self.bottleneck_proj(new_style_img_feature_proj)

        if self.training:
            cls_score = self.classifier(feat)
            cls_score_proj = self.classifier_proj(feat_proj)
            if use_style_transfer != "use":
                if oldfeat is None:
                    return [cls_score, cls_score_proj], [img_feature_last, img_feature,
                                                         img_feature_proj], img_feature_proj, None
                else:
                    oldFeat = self.bottleneck(oldfeat[1])
                    oldFeatProj = self.bottleneck_proj(oldfeat[2])
                    oldScore = self.classifier(oldFeat)
                    oldScoreProj = self.classifier_proj(oldFeatProj)
                    return [cls_score, cls_score_proj], [img_feature_last, img_feature,
                                                     img_feature_proj], img_feature_proj, [oldScore, oldScoreProj]
            else:
                new_style_cls_score = self.classifier(new_style_feat)
                new_style_cls_score_proj = self.classifier_proj(new_style_feat_proj)
                if oldfeat is None:
                    return [cls_score, cls_score_proj, new_style_cls_score, new_style_cls_score_proj], [img_feature_last, img_feature, img_feature_proj, new_style_img_feature_last,
                            new_style_img_feature, new_style_img_feature_proj], [img_feature_proj,new_style_img_feature_proj], None
                else:
                    oldFeat = self.bottleneck(oldfeat[1])
                    oldFeatProj = self.bottleneck_proj(oldfeat[2])
                    oldScore = self.classifier(oldFeat)
                    oldScoreProj = self.classifier_proj(oldFeatProj)
                    return [cls_score, cls_score_proj, new_style_cls_score, new_style_cls_score_proj],\
                           [img_feature_last, img_feature, img_feature_proj, new_style_img_feature_last,new_style_img_feature, new_style_img_feature_proj],\
                           [img_feature_proj, new_style_img_feature_proj],\
                           [oldScore, oldScoreProj]
        else:
            if self.neck_feat == 'after':
                # print("Test with feature after BN")
                return torch.cat([feat, feat_proj], dim=1)
            else:
                return torch.cat([img_feature, img_feature_proj], dim=1)


    def continue_load_param_with_prompt_learner(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            if "image_encoder" in i or "prompt_learner" in i:
                self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def continue_load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            if "image_encoder" in i:
                self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))


def make_model(cfg, num_class):
    model = build_transformer(num_class, cfg)
    return model


from .clip import clip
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


class PromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()
        if dataset_name == "VehicleID" or dataset_name == "veri":
            ctx_init = "A photo of a X X X X vehicle."
        else:
            ctx_init = "A photo of a X X X X person."

        ctx_dim = 768
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        n_ctx = 4
        
        tokenized_prompts = clip.tokenize(ctx_init).cuda()  # 将文本转换为整数tensor
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)  # 将整数tensor转换为词嵌入序列
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype) 
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors) 

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        # 将张量注册为模型的缓冲区（buffer）的方法之一。缓冲区是一种特殊的张量，它们被绑定到模型，并且在模型的状态字典中以不可训练参数的形式存储。
        self.register_buffer("token_prefix", embedding[:, :n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx:, :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, label):
        cls_ctx = self.cls_ctx[label] 
        b = label.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1) 
        suffix = self.token_suffix.expand(b, -1, -1) 
            
        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                cls_ctx,     # (n_cls, n_ctx, dim)
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        ) 

        return prompts 

