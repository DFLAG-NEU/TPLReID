import torch

def make_optimizer(cfg, model, center_criterion):
    params = []
    for key, value in model.named_parameters():
        # if value.requires_grad is False:
        #     print("init "+key+" is no_grad")
        # if "resblocks" in key and "adapter" not in key:
        #     value.requires_grad = False
        # if not value.requires_grad:
        #     continue
        # else:
        #     print(key+"-----need grad")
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


    if cfg.SOLVER_OPTIMIZER_NAME == 'SGD':
        optimizer = getattr(torch.optim, cfg.SOLVER_OPTIMIZER_NAME)(params, momentum=cfg.SOLVER_MOMENTUM)
    elif cfg.SOLVER_OPTIMIZER_NAME == 'AdamW':
        optimizer = torch.optim.AdamW(params, lr=cfg.SOLVER_BASE_LR, weight_decay=cfg.SOLVER_WEIGHT_DECAY)
    else:
        optimizer = getattr(torch.optim, cfg.SOLVER_OPTIMIZER_NAME)(params)
    optimizer_center = torch.optim.SGD(center_criterion.parameters(), lr=cfg.SOLVER_CENTER_LR)

    return optimizer, optimizer_center