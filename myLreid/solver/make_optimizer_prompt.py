import torch


def make_optimizer_1stage(cfg, model):
    params = []
    keys = []
    for key, value in model.named_parameters():
        if "prompt_learner" in key:
            lr = cfg.SOLVER_STAGE1_BASE_LR
            weight_decay = cfg.SOLVER_STAGE1_WEIGHT_DECAY
            params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]
            keys += [key]
    optimizer = getattr(torch.optim, cfg.SOLVER_OPTIMIZER_NAME)(params)
    return optimizer


def make_optimizer_2stage(cfg, model, center_criterion):
    params = []
    keys = []
    for key, value in model.named_parameters():
        if "text_encoder" in key:
            value.requires_grad_(False)
            continue
        if "prompt_learner" in key:
            value.requires_grad_(False)
            continue
        if not value.requires_grad:
            continue
        lr = cfg.SOLVER_BASE_LR
        weight_decay = cfg.SOLVER_WEIGHT_DECAY
        if "bias" in key:
            lr = cfg.SOLVER_BASE_LR * cfg.SOLVER_BIAS_LR_FACTOR
            weight_decay = cfg.SOLVER_WEIGHT_DECAY_BIAS
        if cfg.SOLVER_LARGE_FC_LR:
            if "classifier" in key or "arcface" in key:
                lr = cfg.SOLVER_BASE_LR * 2
                print('Using two times learning rate for fc ')

        params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]
        keys += [key]

    optimizer = getattr(torch.optim, cfg.SOLVER_OPTIMIZER_NAME)(params)
    optimizer_center = None

    return optimizer, optimizer_center
