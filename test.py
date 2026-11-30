import sys
import time
import os
import csv
import torch
import logging
from util import Logger, printSet
from validate import validate
from options.test_options import TestOptions
from networks.model_factory import create_model
from data import create_dataloader
import numpy as np
import random

def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False

seed_torch(100)


def infer_num_generator_classes(checkpoint, model_state):
    if isinstance(checkpoint, dict) and 'num_generator_classes' in checkpoint:
        return int(checkpoint['num_generator_classes'])

    final_weight = model_state.get('generator_classifier.weight')
    if final_weight is not None:
        return final_weight.shape[0]

    generator_weights = []
    for key, value in model_state.items():
        if key.startswith('generator_classifier.') and key.endswith('.weight'):
            parts = key.split('.')
            if len(parts) > 2 and parts[1].isdigit():
                generator_weights.append((int(parts[1]), value))
    if generator_weights:
        return max(generator_weights, key=lambda item: item[0])[1].shape[0]

    return 0


DetectionTests = {
    'AIGI-26': { 'dataroot': 'G:\\AIGI-26\\test',
                     'no_resize': False, # Due to the different shapes of images in the dataset, resizing is required during batch detection.
                     'no_crop': True,
                   },
    # 'AIGIBench': { 'dataroot': 'F:\\AIGIDatasets\\AIGIBench\\test',
    #                  'no_resize': False, # Due to the different shapes of images in the dataset, resizing is required during batch detection.
    #                  'no_crop': True,
    #                },
    # 'Treasure': { 'dataroot': 'G:\\Treasure\\test',
    #                  'no_resize': False, # Due to the different shapes of images in the dataset, resizing is required during batch detection.
    #                  'no_crop': True,
    #                },
    # 'DailyBench': { 'dataroot': 'G:\\DailyBench\\test',
    #                  'no_resize': False, # Due to the different shapes of images in the dataset, resizing is required during batch detection.
    #                  'no_crop': True,
    #                },
}

# Set up logging
logging.basicConfig(filename='log_test.log', level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger()

opt = TestOptions().parse(print_options=False)
log_msg = f'Model_path {opt.model_path}'
print(log_msg)
logger.info(log_msg)

# Get model
checkpoint = torch.load(opt.model_path, map_location='cpu')
model_state = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
opt.num_generator_classes = infer_num_generator_classes(checkpoint, model_state)
if isinstance(checkpoint, dict) and 'generator_classes' in checkpoint:
    opt.generator_classes = checkpoint['generator_classes']
if isinstance(checkpoint, dict):
    for key, value in checkpoint.get('model_config', {}).items():
        setattr(opt, key, value)
model = create_model(opt, num_classes=1, pretrained_for_new_train=False)
model.load_state_dict(model_state, strict=True)
model.cuda()
model.eval()

for testSet in DetectionTests.keys():
    dataroot = DetectionTests[testSet]['dataroot']
    printSet(testSet)
    logger.info(testSet)

    accs = []
    aps = []
    r_accs = []
    f_accs = []
    current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    print(current_time)
    logger.info(current_time)

    for v_id, val in enumerate(os.listdir(dataroot)):
        opt.dataroot = '{}/{}'.format(dataroot, val)
        opt.classes = '' # os.listdir(opt.dataroot) if multiclass[v_id] else ['']
        opt.no_resize = DetectionTests[testSet]['no_resize']
        opt.no_crop = DetectionTests[testSet]['no_crop']
        dataloader = create_dataloader(opt)
        # validate(model, dataloader)
        acc, ap, r_acc, f_acc = validate(model, dataloader)
        accs.append(acc)
        aps.append(ap)
        r_accs.append(r_acc)
        f_accs.append(f_acc)
        log_msg = "({} {:12}) acc: {:.1f}; ap: {:.1f}; r_acc: {:.1f}; f_acc: {:.1f}" \
            .format(v_id, val, acc * 100, ap * 100, r_acc * 100, f_acc * 100)
        print(log_msg)
        logger.info(log_msg)

    mean_acc = np.array(accs).mean() * 100
    mean_ap = np.array(aps).mean() * 100
    mean_r_acc = np.array(r_accs).mean() * 100
    mean_f_acc = np.array(f_accs).mean() * 100

    log_msg = "({} {:10}) acc: {:.1f}; ap: {:.1f}; r_acc: {:.1f} f_acc: {:.1f}" \
        .format(v_id + 1, 'Mean', mean_acc, mean_ap, mean_r_acc, mean_f_acc)
    print(log_msg)
    logger.info(log_msg)
    print('*' * 25)
    logger.info('*' * 25)