import torch


cfg_blurs = {
    1: 0, 2: 0, 3: 0, 4: 4, 5: 8, 6: 16, 7: 0, 8: 0, 9: 0, 10: 0, 11: 0, 12: 0, 13: 0, 14: 0, 15: 0, 16: 0,
    17: 4, 18: 8, 19: 16, 20: 0, 21: 0, 22: 0, 23: 8, 24: 16, 25: 8, 26: 0, 27: 0, 28: 2, 29: 4, 30: 8, 31: 16,
    32: 0, 33: 0, 34: 2, 35: 4, 36: 8, 37: 16, 38: 0, 39: 0, 40: 0, 41: 0, 42: 4, 43: 8, 44: 16, 45: 12, 46: 12,
    47: [4, 8], 48: [6, 8], 49: [4, 12], 50: [6, 12], 51: [8, 12], 52: [8, 16], 53: [2, 8], 54: [2, 12], 55: [12, 16],
    56: [2, 8], 57: [2, 16], 58: 8, 59: 0, 60: 8,
}

configurations = {
    # 1 - original.
    # 2 - debug (1 gpu)
    # 3 - Blur 0
    # 4 - Blur 4
    # 5 - Blur 8
    # 6 - Blur 16
    # 7 - Blur 0 (same as 3, with suffix '_rep').
    # 8 - Blur 0 (same as 3, with suffix '_printLR2').
    # 9 - Blur 0 (same as 3, with suffix '_use_clamp'). Ran this job after changing code in
    #       head.metrics.ArcFace.forward: added clamp, to avoid cosine values > 1 (try to solve nan loss issue 4/2/26).
    # 10 - Blur 0 (copied config 4 which yeilded good training results, but cfg_blurs[10] = 10 so 'IR_SE_50_ArcFace_Blur0'
    # 11 - Blur 0 (copied config 4 but with suffix try_not_open_out). Accidently didn't change BLUR, so blur=4.
    # 12 - Blur 0, 2 workers (copied config 11, suffix: 2workers, NUM_WORKERS = 2).
    # 13 - Blur 0, copied config 3, but new mean & std rgb values (according to get_dataset_stats). suffix: "_norm_rgb".
    # 14 - Blur 0, norm rgb + 2 workers (copied config 13, suffix: norm_rgb_2workers, NUM_WORKERS = 2).
    # 15 - Blur 0, 4 workers (copied config 12, suffix: "_norm_rgb", NUM_WORKERS = 4).
    # 16 - Blur 0, 2 workers, 1 gpu (copied config 12, suffix: "_2wrkrs_1gpu", NUM_WORKERS = 2, GPU_ID = [0]).
    #       need to ask for 70GB to get A100.
    # 17 - Blur 4 (copied config 12, but cfg_blurs[17]=4, so suffix "blur4_2workers").
    # 18 - Blur 8 (copied config 12, but cfg_blurs[18]=8, so suffix "blur8_2workers").
    # 19 - Blur 16 (copied config 12, but cfg_blurs[19]=16, so suffix "blur16_2workers").
    # 20 - Blur 0, 2 workers, 1 gpu, for running in public queue "gpu-short" (copied config 16, but with suffix
    #       "_2wrkrs_1gpu_public" + Changed MULTI_GPU=False).
    # 21 - Blur 0, for printing cosine (copied config 9 "use_clamp" which failed, added PRINT_COSINE=TRUE, NUM_EPOCH=5)
    # 22 - Blur 0, 8 workers, don't open out (copied config 11, but cfg_blurs[22]=0 + changed NUM_WORKERS=8.)
    # 23 - Blur 8, 8 workers, don't open out (copied config 11, but cfg_blurs[23]=8 + changed NUM_WORKERS=8.)
    # 24 - Blur 16, 8 workers, don't open out (copied config 11, but cfg_blurs[24]=16 + changed NUM_WORKERS=8.)
    # 25 - Blur 8, for printing cosine (copied config 21 but cfg_blurs[25]=8)
    # 26 = Blur 0, copied config 12 (2 workers), and added MARGIN=0.3 & SCALE=45 (instead of defaults: 0.5, 64).
    # 27 = Blur 0, copied config 12 (2 workers), run after adding watchdog to train.py so suf "blur0_2wrkrs_watchdog".
    # 28 = Blur 2, copied config 12 (2 workers), run after adding watchdog to train.py so suf "blur2_2wrkrs_watchdog".
    # 29 = Blur 4, copied config 12 (2 workers), run after adding watchdog to train.py so suf "blur4_2wrkrs_watchdog".
    # 30 = Blur 8, copied config 12 (2 workers), run after adding watchdog to train.py so suf "blur8_2wrkrs_watchdog".
    # 31 = Blur 16, copied config 12 (2 workers), run after adding watchdog to train.py so suf "blur16_2wrkrs_watchdog".
    # 32 = Blur 0, copied config 12 (2 workers), Change GPU_IDs=[0,1], Use 'cores' in command (instead of 'threads').
    # 33 = Blur 0, copied config 32 (core), Change NUM_WORKERS=4.
    # 34 = Blur 2, copied config 26 (change margin and scale), but cfg_blurs[34]=2.
    # 35 = Blur 4, copied config 26 (change margin and scale), but cfg_blurs[35]=4.
    # 36 = Blur 8, copied config 26 (change margin and scale), but cfg_blurs[34]=8.
    # 37 = Blur 16, copied config 26 (change margin and scale), but cfg_blurs[34]=16.
    # 38 = Blur 0, copied config 32 ('core', 2 workers), Back to 4 gpus (GPU_IDs=[0,1,2,3]).
    # 39 = Blur 0, copied config 34 ('core', 4 workers), Back to 4 gpus (GPU_IDs=[0,1,2,3]).
    # 40 = Blur 0, copied config 20 (public queue, 1 gpu, 2 workers), but se 'cores' in command (instead of 'threads').
    # 41 = Blur 0, Same as 40 but with 4 workers.
    # 19/3/26 - VarBlur:
    # 42 = Blur 0-4, copied config 29 (2 workers, blur 4), changed Blur=0 and added BLUR_MAX=4.
    # 43 = Blur 0-8, copied config 42 (2 workers, blur 0-4), changed BLUR_MAX=8.
    # 44 = Blur 0-16, copied config 43 (2 workers, blur 0-8), changed BLUR_MAX=16.
    # 19/4/26 - Add blur 12 & var-blur without high-res:
    # 45 - Blur 12, copied config 27 (2 workers, blur=0), changed Blur=12.
    # 46 - Blur 0-12, copied config 44 (2 workers, blur=0-16), changed BLUR_MAX=12.
    # 47 - Blur 4-8, copied config 43 (2 workers, blur=0-8), changed BLUR=4.
    # 48 - Blur 6-8, copied config 47 (2 workers, blur4-8), changed BLUR=6.
    # 49 - Blur 4-12, copied config 47 (2 workers, blur=4-8), changed BLUR_MAX=12.
    # 50 - Blur 6-12, copied config 49 (2 workers, blur=4-12), changed BLUR=6.
    # 51 - Blur 8-12, copied config 49 (2 workers, blur=4-12), changed BLUR=8.
    # 52 - Blur 8-16, copied config 51 (2 workers, blur=8-12), changed BLUR_MAX=16.
    # 53 - Blur 2-8, copied config 47 (2 workers, blur=4-8), changed BLUR=2.
    # 54 - Blur 2-12, copied config 49 (2 workers, blur=4-12), changed BLUR=2.
    # 55 - Blur 12-16, copied config 44 (2 workers, blur=0-16, changed BLUR=12.
    # 56 - Blur 2-8 (same as 53, with suffix '_rep').
    # 57 - Blur 2-16, copied config 54 (2 workers, blur=2-12), changed BLUR_MAX=16.
    # 58 - Blur 8, copied config 30, but add SAVE_CHECKPOINT_EVERY=10, and suf "save_checkpoints".
    # 59 - Blur 0, copied config 12, but add SAVE_CHECKPOINT_EVERY=10, and suf "save_checkpoints".
    # 60 - Blur 0-8, copied config 43, but add SAVE_CHECKPOINT_EVERY=10, and suf "save_checkpoints".

    1: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/peter/Project/face.evoLVe.PyTorch/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/peter/Project/face.evoLVe.PyTorch/model', # the root to buffer your checkpoints
        LOG_ROOT = '/home/peter/Project/face.evoLVe.PyTorch/log', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = './', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = './', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 125, # total epoch number (use the firt 1/25 epochs to warm up)
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [35, 65, 95], # epoch stages to decay learning rate

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
    ),

    2: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[2]}_db', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[2]}_db', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[2]}_db', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging: [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[2],
        MARGIN = 0.3,
        SCALE = 45
    ),

    3: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[3]}', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[3]}', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[3]}', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[3],
    ),

    4: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[4]}', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[4]}', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[4]}', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[4],
    ),

    5: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[5]}', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[5]}', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[5]}', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[5],
    ),

    6: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[6]}', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[6]}', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[6]}', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[6],
    ),

    7: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[7]}_rep', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[7]}_rep', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[7]}_rep', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[7],
    ),

    8: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[8]}_printLR2', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[8]}_printLR2', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[8]}_printLR2', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[8],
    ),

    9: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[9]}_use_clamp', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[9]}_use_clamp', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[9]}_use_clamp', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[9],
    ),

    10: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[10]}', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[10]}', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[10]}', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[10],
    ),

    11: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[11]}_try_not_open_out', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[11]}_try_not_open_out', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[11]}_try_not_open_out', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[4],
    ),

    12: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[12]}_2workers', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[12]}_2workers', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[12]}_2workers', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[12],
    ),

    13: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[13]}_norm_rgb', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[13]}_norm_rgb', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[13]}_norm_rgb', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN =  [0.541, 0.432, 0.379], # Obtained from get_dataset_stats.
        RGB_STD = [0.286, 0.254, 0.248],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[13],
    ),

    14: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[14]}_norm_rgb_2workers', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[14]}_norm_rgb_2workers', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[14]}_norm_rgb_2workers', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN =  [0.541, 0.432, 0.379], # Obtained from get_dataset_stats.
        RGB_STD = [0.286, 0.254, 0.248],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[14],
    ),

    15: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[15]}_4workers', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[15]}_4workers', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[15]}_4workers', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 4,
        BLUR = cfg_blurs[15],
    ),

    16: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[16]}_2wrkrs_1gpu', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[16]}_2wrkrs_1gpu', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[16]}_2wrkrs_1gpu', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging / single gpu - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[16],
    ),

    17: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[17]}_2workers', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[17]}_2workers', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[17]}_2workers', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[17],
    ),

    18: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[18]}_2workers', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[18]}_2workers', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[18]}_2workers', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[18],
    ),

    19: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[19]}_2workers', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[19]}_2workers', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[19]}_2workers', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[19],
    ),

    20: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[20]}_2wrkrs_1gpu_public', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[20]}_2wrkrs_1gpu_public', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[20]}_2wrkrs_1gpu_public', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = False, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging / single gpu - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[20],
    ),

    21: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[21]}_print_cosine', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[21]}_print_cosine', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[21]}_print_cosine', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 5, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[21],
        PRINT_COSINE = True
    ),

    22: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[22]}_8wrkrs_try_not_open_out', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[22]}_8wrkrs_try_not_open_out', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[22]}_8wrkrs_try_not_open_out', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 8,
        BLUR = cfg_blurs[22],
    ),

    23: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[23]}_8wrkrs_try_not_open_out', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[23]}_8wrkrs_try_not_open_out', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[23]}_8wrkrs_try_not_open_out', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 8,
        BLUR = cfg_blurs[23],
    ),

    24: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[24]}_8wrkrs_try_not_open_out', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[24]}_8wrkrs_try_not_open_out', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[24]}_8wrkrs_try_not_open_out', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 8,
        BLUR = cfg_blurs[24],
    ),

    25: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[25]}_print_cosine', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[25]}_print_cosine', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[25]}_print_cosine', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 5, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 0,
        BLUR = cfg_blurs[25],
        PRINT_COSINE = True
    ),

    26: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[26]}_m0.3_s45', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[26]}_m0.3_s45', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[26]}_m0.3_s45', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[26],
        MARGIN = 0.3,
        SCALE = 45
    ),

    27: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[27]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[27]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[27]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[27],
    ),

    28: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[28]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[28]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[28]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[28],
    ),

    29: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[29]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[29]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[29]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[29],
    ),

    30: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[30]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[30]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[30]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[30],
    ),

    31: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[31]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[31]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[31]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[31],
    ),

    32: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[32]}_2gpu_2wrkr_8core', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[32]}_2gpu_2wrkr_8core', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[32]}_2gpu_2wrkr_8core', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[32],
    ),

    33: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[33]}_2gpu_4wrkr_8core', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[33]}_2gpu_4wrkr_8core', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[33]}_2gpu_4wrkr_8core', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 4,
        BLUR = cfg_blurs[33],
    ),

    34: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[34]}_m0.3_s45', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[34]}_m0.3_s45', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[34]}_m0.3_s45', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[34],
        MARGIN = 0.3,
        SCALE = 45
    ),

    35: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[35]}_m0.3_s45', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[35]}_m0.3_s45', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[35]}_m0.3_s45', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[35],
        MARGIN = 0.3,
        SCALE = 45
    ),

    36: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[36]}_m0.3_s45', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[36]}_m0.3_s45', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[36]}_m0.3_s45', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[36],
        MARGIN = 0.3,
        SCALE = 45
    ),

    37: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[37]}_m0.3_s45', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[37]}_m0.3_s45', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[37]}_m0.3_s45', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[37],
        MARGIN = 0.3,
        SCALE = 45
    ),

    38: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[38]}_2wrkr_8core', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[38]}_2wrkr_8core', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[38]}_2wrkr_8core', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[38],
    ),

    39: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[39]}_4wrkr_8core', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[39]}_4wrkr_8core', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[39]}_4wrkr_8core', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 4,
        BLUR = cfg_blurs[39],
    ),

    40: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[40]}_2wrkrs_1gpu_public_4core', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[40]}_2wrkrs_1gpu_public_4core', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[40]}_2wrkrs_1gpu_public_4core', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = False, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging / single gpu - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[40],
    ),

    41: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[41]}_4wrkrs_1gpu_public_4core', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[41]}_4wrkrs_1gpu_public_4core', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[41]}_4wrkrs_1gpu_public_4core', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = False, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging / single gpu - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 4,
        BLUR = cfg_blurs[41],
    ),

    42: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur0-{cfg_blurs[42]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur0-{cfg_blurs[42]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur0-{cfg_blurs[42]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = 0,
        BLUR_MAX = cfg_blurs[42],
    ),

    43: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur0-{cfg_blurs[43]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur0-{cfg_blurs[43]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur0-{cfg_blurs[43]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = 0,
        BLUR_MAX = cfg_blurs[43],
    ),

    44: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur0-{cfg_blurs[44]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur0-{cfg_blurs[44]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur0-{cfg_blurs[44]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = 0,
        BLUR_MAX = cfg_blurs[44],
    ),

    45: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[45]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[45]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[45]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[45],
    ),

    46: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur0-{cfg_blurs[46]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur0-{cfg_blurs[46]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur0-{cfg_blurs[46]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = 0,
        BLUR_MAX = cfg_blurs[46],
    ),

    47: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[47][0]}-{cfg_blurs[47][1]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[47][0]}-{cfg_blurs[47][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[47][0]}-{cfg_blurs[47][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[47][0],
        BLUR_MAX = cfg_blurs[47][1],
    ),

    48: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[48][0]}-{cfg_blurs[48][1]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[48][0]}-{cfg_blurs[48][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[48][0]}-{cfg_blurs[48][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[48][0],
        BLUR_MAX = cfg_blurs[48][1],
    ),

    49: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[49][0]}-{cfg_blurs[49][1]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[49][0]}-{cfg_blurs[49][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[49][0]}-{cfg_blurs[49][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[49][0],
        BLUR_MAX = cfg_blurs[49][1],
    ),

    50: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[50][0]}-{cfg_blurs[50][1]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[50][0]}-{cfg_blurs[50][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[50][0]}-{cfg_blurs[50][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[50][0],
        BLUR_MAX = cfg_blurs[50][1],
    ),

    51: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[51][0]}-{cfg_blurs[51][1]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[51][0]}-{cfg_blurs[51][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[51][0]}-{cfg_blurs[51][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[51][0],
        BLUR_MAX = cfg_blurs[51][1],
    ),

    52: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[52][0]}-{cfg_blurs[52][1]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[52][0]}-{cfg_blurs[52][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[52][0]}-{cfg_blurs[52][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[52][0],
        BLUR_MAX = cfg_blurs[52][1],
    ),

    53: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[53][0]}-{cfg_blurs[53][1]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[53][0]}-{cfg_blurs[53][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[53][0]}-{cfg_blurs[53][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[53][0],
        BLUR_MAX = cfg_blurs[53][1],
    ),

    54: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[54][0]}-{cfg_blurs[54][1]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[54][0]}-{cfg_blurs[54][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[54][0]}-{cfg_blurs[54][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[54][0],
        BLUR_MAX = cfg_blurs[54][1],
    ),

    55: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[55][0]}-{cfg_blurs[55][1]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[55][0]}-{cfg_blurs[55][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[55][0]}-{cfg_blurs[55][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[55][0],
        BLUR_MAX = cfg_blurs[55][1],
    ),

    56: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[56][0]}-{cfg_blurs[56][1]}_2wrkrs_watchdog_rep', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[56][0]}-{cfg_blurs[56][1]}_2wrkrs_watchdog_rep', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[56][0]}-{cfg_blurs[56][1]}_2wrkrs_watchdog_rep', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[56][0],
        BLUR_MAX = cfg_blurs[56][1],
    ),

    57: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[57][0]}-{cfg_blurs[57][1]}_2wrkrs_watchdog', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[57][0]}-{cfg_blurs[57][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[57][0]}-{cfg_blurs[57][1]}_2wrkrs_watchdog', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[57][0],
        BLUR_MAX = cfg_blurs[57][1],
    ),

    58: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[58]}_save_checkpoints', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[58]}_save_checkpoints', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[58]}_save_checkpoints', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[58],
        SAVE_CHECKPOINT_EVERY=10,
    ),

    59: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur{cfg_blurs[59]}_save_checkpoints', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[59]}_save_checkpoints', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur{cfg_blurs[59]}_save_checkpoints', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = cfg_blurs[59],
        SAVE_CHECKPOINT_EVERY=10,
    ),

    60: dict(
        SEED = 1337, # random seed for reproduce results

        DATA_ROOT = '/home/projects/bagon/ilanaveh/data', # the parent root where your train/val/test data are stored
        MODEL_ROOT = '/home/projects/bagon/ilanaveh/code/face.evoLVe/model', # the root to buffer your checkpoints
        LOG_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/log/IR_SE_50_ArcFace_Blur0-{cfg_blurs[60]}_save_checkpoints', # the root to log your train/val status
        BACKBONE_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur0-{cfg_blurs[60]}_save_checkpoints', # the root to resume training from a saved checkpoint
        HEAD_RESUME_ROOT = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/IR_SE_50_ArcFace_Blur0-{cfg_blurs[60]}_save_checkpoints', # the root to resume training from a saved checkpoint

        BACKBONE_NAME = 'IR_SE_50', # support: ['ResNet_50', 'ResNet_101', 'ResNet_152', 'IR_50', 'IR_101', 'IR_152', 'IR_SE_50', 'IR_SE_101', 'IR_SE_152']
        HEAD_NAME = 'ArcFace', # support:  ['Softmax', 'ArcFace', 'CosFace', 'SphereFace', 'Am_softmax']
        LOSS_NAME = 'Focal', # support: ['Focal', 'Softmax']

        INPUT_SIZE = [112, 112], # support: [112, 112] and [224, 224]
        RGB_MEAN = [0.5, 0.5, 0.5], # for normalize inputs to [-1, 1]
        RGB_STD = [0.5, 0.5, 0.5],
        EMBEDDING_SIZE = 512, # feature dimension
        BATCH_SIZE = 512,
        DROP_LAST = True, # whether drop the last batch to ensure consistent batch_norm statistics
        LR = 0.1, # initial LR
        NUM_EPOCH = 120, # total epoch number (use the firt 1/25 epochs to warm up)  *-- change from 125
        WEIGHT_DECAY = 5e-4, # do not apply to batch_norm parameters
        MOMENTUM = 0.9,
        STAGES = [30, 60, 90], # epoch stages to decay learning rate  *-- Change from [35, 65, 95]

        DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        MULTI_GPU = True, # flag to use multiple GPUs; if you choose to train with single GPU, you should first run "export CUDA_VISILE_DEVICES=device_id" to specify the GPU card you want to use
        GPU_ID = [0, 1, 2, 3], # specify your GPU ids  *-- Original: [0, 1, 2, 3]; for debugging - change to [0]
        PIN_MEMORY = True,
        NUM_WORKERS = 2,
        BLUR = 0,
        BLUR_MAX = cfg_blurs[60],
        SAVE_CHECKPOINT_EVERY=10,
    ),


}
