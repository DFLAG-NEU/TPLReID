import ast
import random
from datetime import timedelta

import torch
import numpy as np
import os
import argparse
import time
from myLreid.utils.logger import setup_logger
from myLreid.data_loader import IncrementalReIDLoaders
from myLreid.model.make_model_clipreid import make_model, Style_Extraction
from myLreid.loss.make_loss import make_loss
# from myLreid.solver.make_optimizer import make_optimizer
from myLreid.solver.make_optimizer_prompt import make_optimizer_1stage,make_optimizer_2stage
from myLreid.solver.lr_scheduler import WarmupMultiStepLR
from myLreid.utils.meter import AverageMeter
from myLreid.utils.metrics import R1_mAP_eval
from torch.cuda import amp
from myLreid.loss.supcontrast import SupConLoss
import torch.distributed as dist
from myLreid.solver.scheduler_factory import create_scheduler

torch.cuda.device_count()

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def main(cfg):

    set_seed(cfg.seed)

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 创建log打印对象
    logger = setup_logger("TP-Lreid", output_dir, if_train=True)
    logger.info("Saving model in the path :{}".format(cfg.OUTPUT_DIR))
    logger.info(cfg)

    # # 创建dataloader
    loaders = IncrementalReIDLoaders(config)
    eoochs1 = cfg.SOLVER_STAGE1_MAX_EPOCHS
    epochs2 = cfg.SOLVER_MAX_EPOCHS

    device = cfg.local_rank

    for current_step in range(0, loaders.total_step):

        model = make_model(cfg, num_class=loaders.continual_num_pid_per_step[current_step])
        if current_step != 0:
            oldmodel = make_model(cfg, num_class=loaders.continual_num_pid_per_step[current_step])
            print(os.path.join(cfg.OUTPUT_DIR, cfg.MODEL_NAME +'_{}_{}.pth'.format(epochs2, current_step-1)))
            model.continue_load_param_with_prompt_learner(os.path.join(cfg.OUTPUT_DIR, cfg.MODEL_NAME +'_{}_{}.pth'.format(epochs2, current_step-1)))
            oldmodel.continue_load_param_with_prompt_learner(os.path.join(cfg.OUTPUT_DIR, cfg.MODEL_NAME +'_{}_{}.pth'.format(epochs2, current_step-1)))
        else:
            oldmodel = None


        model.to(device)

        # 创建损失函数
        loss_func, center_criterion = make_loss(cfg, num_classes=loaders.continual_num_pid_per_step[current_step])

        # 创建优化器
        optimizer1 = make_optimizer_1stage(cfg, model)
        scheduler1 = create_scheduler(optimizer1, cfg.SOLVER_STAGE1_MAX_EPOCHS, cfg.SOLVER_STAGE1_LR_MIN,
                                      cfg.SOLVER_STAGE1_WARMUP_LR_INIT, cfg.SOLVER_WARMUP_EPOCHS)

        # train stage1
        loss_meter = AverageMeter()
        scaler = amp.GradScaler()
        xent = SupConLoss(device)


        for epoch in range(1, eoochs1 + 1):
            loss_meter.reset()
            scheduler1.step(epoch)
            model.train()

            for i in range(200):
                optimizer1.zero_grad()
                miniBatch = loaders.continual_train_iter_dict[current_step].next_one()
                while miniBatch[0].size(0) != cfg.p * cfg.k:
                    miniBatch = loaders.continual_train_iter_dict[current_step].next_one()
                img, _, target_cam, dataset_name, vid, image_paths = miniBatch
                img = img.to(device)
                target = vid.to(device)

                with torch.no_grad():
                    with amp.autocast(enabled=True):
                        image_features = model(img, target, get_image=True)

                with amp.autocast(enabled=True):
                    text_features = model(label=target, get_text=True)
                loss_i2t = xent(image_features, text_features, target, target)
                loss_t2i = xent(text_features, image_features, target, target)

                loss = loss_i2t + loss_t2i

                scaler.scale(loss).backward()

                scaler.step(optimizer1)
                scaler.update()

                loss_meter.update(loss.item(), img.shape[0])

                torch.cuda.synchronize()
                if (i + 1) % 50 == 0:
                    logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Base Lr: {:.2e}"
                                .format(epoch, (i + 1), 200,
                                        loss_meter.avg, scheduler1._get_lr(epoch)[0]))

                if epoch % eoochs1 == 0:
                        torch.save(model.state_dict(),
                                   os.path.join(cfg.OUTPUT_DIR, cfg.MODEL_NAME + '_stage1_{}.pth'.format(epoch)))


        # train stage 2
        logger.info('start training')
        if oldmodel != None:
            oldmodel.to(device)
        loss_meter2 = AverageMeter()
        acc_meter2 = AverageMeter()
        scaler2 = amp.GradScaler()
        logger.info("model: {}".format(model))
        optimizer2, _ = make_optimizer_2stage(cfg, model, center_criterion)
        scheduler2 = WarmupMultiStepLR(optimizer2, cfg.SOLVER_STEPS, cfg.SOLVER_GAMMA, cfg.SOLVER_WARMUP_FACTOR,
                                      cfg.SOLVER_WARMUP_ITERS, cfg.SOLVER_WARMUP_METHOD)

        feat_list = []
        target_list = []
        for epoch in range(1, epochs2 + 1):
        # for epoch in range(1, 11):
            start_time = time.time()
            loss_meter2.reset()
            acc_meter2.reset()
            scheduler2.step()

            num_classes = loaders.continual_num_pid_per_step[current_step]

            model.train()


            for n_iter in range(200):
                miniBatch = loaders.continual_train_iter_dict[current_step].next_one()
                while miniBatch[0].size(0) != cfg.p * cfg.k:
                    miniBatch = loaders.continual_train_iter_dict[current_step].next_one()
                img, _, target_cam, dataset_name, vid, image_paths = miniBatch
                optimizer2.zero_grad()
                img = img.to(device)
                target = vid.type(torch.LongTensor).to(device)

                if epoch % 5 ==0:

                    adv_style_mean_std_list_ = Style_Extraction(model, img, target, cfg,
                                                                num_classes=loaders.continual_num_pid_per_step[
                                                                    current_step])

                batch = cfg.p*cfg.k
                i_ter = num_classes // batch
                left = num_classes - batch * (num_classes // batch)
                if left != 0:
                    i_ter = i_ter + 1
                text_features = []
                # start
                with torch.no_grad():
                    for i in range(i_ter):
                        if i + 1 != i_ter:
                            l_list = torch.arange(i * batch, (i + 1) * batch)
                        else:
                            l_list = torch.arange(i * batch, num_classes)
                        with amp.autocast(enabled=True):
                            text_feature = model(label=l_list, get_text=True)
                        text_features.append(text_feature.cpu())
                    text_features = torch.cat(text_features, 0).cuda()

                if oldmodel != None:
                    with torch.no_grad():
                        with amp.autocast(enabled=True):
                            _, old_feat, old_image_features, _ = oldmodel(x=img, label=target)

                    with amp.autocast(enabled=True):
                        if epoch % 5 == 0:
                            score, feat, image_features, old_score = model(img, adv_style_mean_std_list=adv_style_mean_std_list_,
                                                                           oldfeat=old_feat, use_style_transfer="use")
                            logits = image_features[0] @ text_features.t()
                            logits_newStyle = image_features[1] @ text_features.t()
                            loss = loss_func(score, feat, target, i2tscore =[logits, logits_newStyle], oldscore=old_score)

                            if (n_iter+1) % 100 == 0:
                                feat_new = feat[4].cpu().detach().numpy()
                                target_new = target.cpu().detach().numpy()
                                feat_list.append(feat_new)
                                target_list.append(target_new)

                        else:
                            score, feat, image_features, old_score = model(x=img, label=target, oldfeat=old_feat)
                            logits = image_features @ text_features.t()
                            loss = loss_func(score, feat, target, i2tscore=logits, oldscore=old_score)
                else:
                    with amp.autocast(enabled=True):
                        if epoch % 5 == 0:
                            score, feat, image_features, _ = model(img,
                                                                           adv_style_mean_std_list=adv_style_mean_std_list_,
                                                                           use_style_transfer="use")
                            logits = image_features[0] @ text_features.t()
                            logits_newStyle = image_features[1] @ text_features.t()
                            loss = loss_func(score, feat, target, i2tscore=[logits, logits_newStyle])

                            if (n_iter+1) % 100 == 0:
                                feat_new = feat[4].cpu().detach().numpy()
                                target_new = target.cpu().detach().numpy()
                                feat_list.append(feat_new)
                                target_list.append(target_new)

                        else:
                            score, feat, image_features, _ = model(x=img, label=target)
                            logits = image_features @ text_features.t()
                            loss = loss_func(score, feat, target, i2tscore=logits)

                
                scaler2.scale(loss).backward()

                scaler2.step(optimizer2)
                scaler2.update()


                if isinstance(score, list):
                    acc = (score[0].max(1)[1] == target).float().mean()
                else:
                    acc = (score.max(1)[1] == target).float().mean()

                loss_meter2.update(loss.item(), img.shape[0])
                acc_meter2.update(acc, 1)

                torch.cuda.synchronize()
                if (n_iter + 1) % 50 == 0:
                    logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                                .format(epoch, (n_iter + 1), 200,
                                        loss_meter2.avg, acc_meter2.avg, scheduler2.get_lr()[0]))
    
            
            end_time = time.time()
            time_per_batch = (end_time - start_time) / (n_iter + 1)

            logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                            .format(epoch, time_per_batch, img.shape[0] / time_per_batch))

            if epoch % epochs2 == 0:
                torch.save(model.state_dict(),
                        os.path.join(cfg.OUTPUT_DIR, cfg.MODEL_NAME +'_{}_{}.pth'.format(epoch, current_step)))

            
            if epoch % epochs2 == 0:
                model.eval()
                i=0
                for dataname, val_loader in loaders.test_loader_dict.items():

                    logger.info("{} is strat test".format(dataname))
                    print(loaders.queryNums[i])
                    evaluator = R1_mAP_eval(loaders.queryNums[i], max_rank=50, feat_norm=cfg.TEST_FEAT_NORM)
                    i = i + 1
                    evaluator.reset()
                    for n_iter, dataLoader in enumerate(val_loader):
                        for minTestBatch in dataLoader:
                            (img, vid, camid, _, _, _) = minTestBatch
                            with torch.no_grad():
                                img = img.to(device)
                                feat = model(img)
                                evaluator.update((feat, vid, camid))
                    cmc, mAP, _, _, _, _, _ = evaluator.compute()
                    logger.info("mAP: {:.1%}".format(mAP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                    torch.cuda.empty_cache()
                print(cfg.OUTPUT_DIR)

        saved_feature = np.vstack(feat_list)
        saved_target = np.hstack(target_list)
        np.save('generated_feat_{}.npy'.format(current_step), saved_feature)
        np.save('labels_{}.npy'.format(current_step), saved_target)
                


if __name__ == '__main__':

    # 创建命令行解析器
    parser = argparse.ArgumentParser(description="VitLifelongReID TP-LReID Training")
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument("--seed", default=1234, type=int)

    running_time = time.strftime('%Y-%m-%d-%H-%M-%S')
    parser.add_argument("--OUTPUT_DIR", default=f'results/{running_time}')
    parser.add_argument('--joint_train', type=bool, default=False,
                        help='joint all dataset')

    parser.add_argument('--MODEL_NAME', type=str, default="ViT-B-16",
                        help='choice backnone model is ViT-B-16 or RN50')

    parser.add_argument('--MODEL_NECK', type=str, default="bnneck",
                        help='If train with BNNeck, options: "bnneck" or "no"')

    parser.add_argument('--INPUT_SIZE_TRAIN', type=int, nargs='+', default=[256, 128],
                        help='use feature after BNNeck or before ')
    parser.add_argument('--MODEL_STRIDE_SIZE', type=int,  nargs='+', default=[16, 16],
                        help='use feature after BNNeck or before ')
    parser.add_argument('--MODEL_SIE_CAMERA', type=bool, default=False,
                        help='if use SIE') 
    parser.add_argument('--MODEL_SIE_COE', type=float, default=1.0,
                        help='if use SIE, it value')

    parser.add_argument('--TEST_NECK_FEAT', type=str, default="before",
                        help='use feature after BNNeck or before ')
    parser.add_argument('--TEST_FEAT_NORM', type=str, default="yes",
                        help='if use rank')

    # loss
    parser.add_argument('--MODEL_METRIC_LOSS_TYPE', type=str, default="triplet",
                        help='use metric loss type is triplet or softmax ')
    parser.add_argument('--SOLVER_MARGIN', type=float, default=0.3,
                        help='the margin of hard triplet')
    parser.add_argument('--MODEL_IF_LABELSMOOTH', type=str, default="on",
                        help='if use label smooth ')
    parser.add_argument('--MODEL_ID_LOSS_WEIGHT', type=float, default=0.25,
                        help='')
    parser.add_argument('--MODEL_TRIPLET_LOSS_WEIGHT', type=float, default=1.0,
                        help='')
    parser.add_argument('--MODEL_I2T_LOSS_WEIGHT', type=float, default=1.0,
                        help='')
    parser.add_argument('--MODEL_KD_LOSS_WEIGHT', type=float, default=1.0,
                        help='')
    parser.add_argument('--MODEL_STYLE_LOSS', type=float, default=0.0015,
                        help='')

    # solver
    #stage1
    parser.add_argument('--SOLVER_STAGE1_MAX_EPOCHS', type=int, default=120,
                        help='Base learning rate')

    parser.add_argument('--SOLVER_STAGE1_LR_MIN', type=float, default=0.000016,
                        help='Base learning rate')
    parser.add_argument('--SOLVER_STAGE1_WARMUP_LR_INIT', type=float, default=0.00001,
                        help='Base learning rate')
    parser.add_argument('--SOLVER_WARMUP_EPOCHS', type=int, default=5,
                        help='Base learning rate')
    parser.add_argument('--SOLVER_STAGE1_BASE_LR', type=float, default=0.00035,
                        help='Base learning rate')
    parser.add_argument('--SOLVER_STAGE1_WEIGHT_DECAY', type=float, default=1e-4,
                        help='Base learning rate')


    parser.add_argument('--SOLVER_BASE_LR', type=float, default=0.000005,
                        help='Base learning rate')
    parser.add_argument('--SOLVER_WEIGHT_DECAY', type=float, default=0.0001,
                        help='Settings of weight decay')
    parser.add_argument('--SOLVER_BIAS_LR_FACTOR', type=int, default=2,
                        help='Factor of learning bias')
    parser.add_argument('--SOLVER_WEIGHT_DECAY_BIAS', type=float, default=0.0001,
                        help='Settings of weight decay about bias')
    parser.add_argument('--SOLVER_CENTER_LR', type=float, default=0.5,
                        help='Learning rate of SGD to learn the centers of center loss')
    parser.add_argument('--SOLVER_MOMENTUM', type=float, default=0.9,
                        help='')
    parser.add_argument('--SOLVER_LARGE_FC_LR', type=bool, default=False,
                        help='')
    parser.add_argument('--SOLVER_OPTIMIZER_NAME', type=str, default="Adam",
                        help='SGD or Adam or AdamW')
    # parser.add_argument('--SOLVER_MAX_EPOCHS', type=int, default=5,
    #                     help='SGD or Adam or AdamW')
    parser.add_argument('--SOLVER_MAX_EPOCHS', type=int, default=60,
                        help='SGD or Adam or AdamW')
    parser.add_argument('--SOLVER_STEPS', type=int, nargs='+', default=[30, 50],
                        help='wormup milestone')
    parser.add_argument('--SOLVER_GAMMA', type=float, default=0.1,
                        help='control decay vel')
    parser.add_argument('--SOLVER_WARMUP_FACTOR', type=float, default=0.1,
                        help='control warmup vel')
    parser.add_argument('--SOLVER_WARMUP_ITERS', type=int, default=10,
                        help='warmup epoch')
    parser.add_argument('--SOLVER_WARMUP_METHOD', type=str, default="linear",
                        help='warmup use method')

    # dataset configuration
    machine_dataset_path = 'your dataset path'
    parser.add_argument('--datasets_root', type=str, default=machine_dataset_path, help='mix/market/duke/')
    parser.add_argument('--combine_all', type=ast.literal_eval, default=False, help='train+query+gallery as train')
    parser.add_argument('--train_dataset', nargs='+', type=str,
                        default=['market', 'subcuhksysu', 'msmt17', 'cuhk03'])

    parser.add_argument('--test_dataset', nargs='+', type=str,
                                             default=['market','subcuhksysu','msmt17','cuhk03',
                                                      'cuhk01','cuhk02','viper','ilids','prid','grid','sensereid','duke'])


    parser.add_argument('--image_size', type=int, nargs='+', default=[256, 128])
    parser.add_argument('--test_batch_size', type=int, default=64, help='test batch size')
    parser.add_argument('--p', type=int, default=16, help='person count in a batch')
    parser.add_argument('--k', type=int, default=4, help='images count of a person in a batch')
    parser.add_argument('--use_local_label4validation', type=bool, default=True,
                        help='validation use global pid label or not')

    parser.add_argument('--num_identities_per_domain', type=int, default=500,
                        help='250 for 10 steps, 500 for 5 steps, -1 for all aviliable identities')


    parser.add_argument('--use_rea', type=ast.literal_eval, default=True, help="if use random erase")
    parser.add_argument('--use_colorjitor', type=ast.literal_eval, default=False)

    config = parser.parse_args()
    main(config)