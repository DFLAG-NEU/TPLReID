# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import torch.nn.functional as F
from .softmax_loss import CrossEntropyLabelSmooth, LabelSmoothingCrossEntropy
from .triplet_loss import TripletLoss
from .center_loss import CenterLoss
import torch.nn as nn
import torch


class DistillationLoss(nn.Module):
    def __init__(self, temperature=3):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature

    def forward(self, old_output, new_output):
        # img_feature_last, img_feature, img_feature_proj = new_output
        # new_outputs = torch.cat([img_feature_last, img_feature, img_feature_proj], dim =1)
        # old_img_feature_last, old_img_feature, old_img_feature_proj = old_output
        # old_outputs = torch.cat([old_img_feature_last, old_img_feature, old_img_feature_proj], dim=1)
        new_outputs = torch.cat(new_output,dim=1)
        old_outputs = torch.cat(old_output, dim=1)

        # 计算原始模型的软目标
        old_output_softmax = nn.functional.softmax(old_outputs / self.temperature, dim=1)
        new_output_log_softmax = nn.functional.log_softmax(new_outputs / self.temperature, dim=1)

        # 计算原始模型的 KL 散度损失
        kl_loss = nn.KLDivLoss(reduction='batchmean')(new_output_log_softmax, old_output_softmax.detach())

        return kl_loss*64

def make_loss(cfg, num_classes):    # modified by gu
    feat_dim = 2048
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)  # center loss

    if 'triplet' in cfg.MODEL_METRIC_LOSS_TYPE:
        triplet = TripletLoss(cfg.SOLVER_MARGIN)  # triplet loss
        #print("using triplet loss with margin:{}".format(cfg.SOLVER_MARGIN))
    #else:
       # print('expected METRIC_LOSS_TYPE should be triplet'
              #'but got {}'.format(cfg.MODEL_METRIC_LOSS_TYPE))

    if cfg.MODEL_IF_LABELSMOOTH == 'on':
        xent = CrossEntropyLabelSmooth(num_classes=num_classes)
       # print("label smooth on, numclasses:", num_classes)

    def loss_func(score, feat, target, oldfeat=None, oldscore=None, i2tscore=None):
        if cfg.MODEL_METRIC_LOSS_TYPE == 'triplet':
            if cfg.MODEL_IF_LABELSMOOTH == 'on':
                if isinstance(score, list):
                    ID_LOSS = [xent(scor, target) for scor in score[0:]]
                    if len(ID_LOSS)>2:
                        ID_LOSS = sum(ID_LOSS[0:2])/2 + cfg.MODEL_STYLE_LOSS*sum(ID_LOSS[2:4])/2
                    else:
                        ID_LOSS = sum(ID_LOSS)/2
                else:
                    ID_LOSS = xent(score, target)

                if isinstance(feat, list):
                    TRI_LOSS = [triplet(feats, target)[0] for feats in feat[0:]]
                    if len(TRI_LOSS) > 3:
                        TRI_LOSS = sum(TRI_LOSS[0:3]) + cfg.MODEL_STYLE_LOSS*sum(TRI_LOSS[3:6])
                    else:
                        TRI_LOSS = sum(TRI_LOSS)
                else:
                    TRI_LOSS = triplet(feat, target)[0]

                loss = cfg.MODEL_ID_LOSS_WEIGHT * ID_LOSS + cfg.MODEL_TRIPLET_LOSS_WEIGHT * TRI_LOSS

                if i2tscore != None:
                    if isinstance(i2tscore, list):
                        I2TLOSS = [xent(i2tscor, target) for i2tscor in i2tscore[0:]]
                        loss = cfg.MODEL_I2T_LOSS_WEIGHT * I2TLOSS[0] + cfg.MODEL_STYLE_LOSS*ID_LOSS* I2TLOSS[1] + loss
                    else:
                        I2TLOSS = xent(i2tscore, target)
                        loss = cfg.MODEL_I2T_LOSS_WEIGHT * I2TLOSS + loss

                if oldscore != None:
                    if len(oldscore) == 4:
                        cls_KD_LOSS = DistillationLoss()(oldscore[0:2], score[0:2])
                        loss = loss + cfg.MODEL_KD_LOSS_WEIGHT * cls_KD_LOSS
                    else:
                        cls_KD_LOSS = DistillationLoss()(oldscore, score[0:2])
                        loss = loss + cfg.MODEL_KD_LOSS_WEIGHT * cls_KD_LOSS

                return loss
            else:
                if isinstance(score, list):
                    ID_LOSS = [F.cross_entropy(scor, target) for scor in score[0:]]
                    ID_LOSS = sum(ID_LOSS)
                else:
                    ID_LOSS = F.cross_entropy(score, target)

                if isinstance(feat, list):
                        TRI_LOSS = [triplet(feats, target)[0] for feats in feat[0:]]
                        TRI_LOSS = sum(TRI_LOSS)
                else:
                        TRI_LOSS = triplet(feat, target)[0]

                loss = cfg.MODEL_ID_LOSS_WEIGHT * ID_LOSS + cfg.MODEL_TRIPLET_LOSS_WEIGHT * TRI_LOSS

                if oldfeat != None:
                    KD_LOSS = DistillationLoss()(oldfeat, feat)
                    loss = loss + cfg.MODEL_KD_LOSS_WEIGHT*KD_LOSS

                if oldscore != None:
                    cls_KD_LOSS = DistillationLoss()(oldscore, score)
                    loss = loss + cfg.MODEL_KD_LOSS_WEIGHT * cls_KD_LOSS

                return loss
        else:
            print('expected METRIC_LOSS_TYPE should be triplet'
                  'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    return loss_func, center_criterion


