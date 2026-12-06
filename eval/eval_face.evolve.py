"""
30/4/26
Code for running evaluation on face.evolve.
Take code from train.py.
"""
from util.utils import perform_val, get_val_data, get_val_pair
import torch
from backbone.model_irse import IR_SE_50
import os
import matplotlib
matplotlib.use('TkAgg')

# model2load = 'IR_SE_50_ArcFace_Blur0_2workers'
# model2load = 'IR_SE_50_ArcFace_Blur8_2wrkrs_watchdog'
model2load = 'IR_SE_50_ArcFace_Blur0-4_2wrkrs_watchdog'
# model2load = 'IR_SE_50_ArcFace_Blur0-8_2wrkrs_watchdog'
test_blur = 4

INPUT_SIZE = [112, 112]
MULTI_GPU = False
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
EMBEDDING_SIZE = 512  # feature dimension
BATCH_SIZE = 512
BACKBONE = IR_SE_50(INPUT_SIZE)
DATA_ROOT = '/home/projects/bagon/ilanaveh/data'

checkpoint_pth = f'/home/projects/bagon/ilanaveh/code/face.evoLVe/model/{model2load}/checkpoint.pth.tar'
cp = torch.load(checkpoint_pth)
BACKBONE.load_state_dict(cp['backbone_state_dict'])

lfw, lfw_issame = get_val_pair(os.path.join(DATA_ROOT, 'lfw_align_112'), 'lfw')

# lfw, cfp_ff, cfp_fp, agedb, calfw, cplfw, vgg2_fp, lfw_issame, cfp_ff_issame, cfp_fp_issame, agedb_issame, calfw_issame, cplfw_issame, vgg2_fp_issame = get_val_data(DATA_ROOT)

print(f"Perform Evaluation on LFW")
print(f"model: {model2load} (epoch: {cp['epoch']})")
print(f"test blur: {test_blur}")
accuracy_lfw, best_threshold_lfw, roc_curve_lfw = perform_val(MULTI_GPU, DEVICE, EMBEDDING_SIZE, BATCH_SIZE, BACKBONE, lfw, lfw_issame, blur=test_blur)
print(f"Accuracy: {accuracy_lfw}")
accuracy_cfp_ff, best_threshold_cfp_ff, roc_curve_cfp_ff = perform_val(MULTI_GPU, DEVICE, EMBEDDING_SIZE, BATCH_SIZE, BACKBONE, cfp_ff, cfp_ff_issame)
accuracy_cfp_fp, best_threshold_cfp_fp, roc_curve_cfp_fp = perform_val(MULTI_GPU, DEVICE, EMBEDDING_SIZE, BATCH_SIZE, BACKBONE, cfp_fp, cfp_fp_issame)
accuracy_agedb, best_threshold_agedb, roc_curve_agedb = perform_val(MULTI_GPU, DEVICE, EMBEDDING_SIZE, BATCH_SIZE, BACKBONE, agedb, agedb_issame)
accuracy_calfw, best_threshold_calfw, roc_curve_calfw = perform_val(MULTI_GPU, DEVICE, EMBEDDING_SIZE, BATCH_SIZE, BACKBONE, calfw, calfw_issame)
accuracy_cplfw, best_threshold_cplfw, roc_curve_cplfw = perform_val(MULTI_GPU, DEVICE, EMBEDDING_SIZE, BATCH_SIZE, BACKBONE, cplfw, cplfw_issame)
accuracy_vgg2_fp, best_threshold_vgg2_fp, roc_curve_vgg2_fp = perform_val(MULTI_GPU, DEVICE, EMBEDDING_SIZE, BATCH_SIZE, BACKBONE, vgg2_fp, vgg2_fp_issame)
print("LFW Acc: {}, CFP_FF Acc: {}, CFP_FP Acc: {}, AgeDB Acc: {}, CALFW Acc: {}, CPLFW Acc: {}, VGG2_FP Acc: {}".format(accuracy_lfw, accuracy_cfp_ff, accuracy_cfp_fp, accuracy_agedb, accuracy_calfw, accuracy_cplfw, accuracy_vgg2_fp))