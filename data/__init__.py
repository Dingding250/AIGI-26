import torch
import numpy as np
from torch.utils.data.sampler import WeightedRandomSampler

from .datasets import dataset_folder

import os


class GeneratorAuxDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, generator_label, ignore_index=-1):
        self.dataset = dataset
        self.generator_label = generator_label
        self.ignore_index = ignore_index
        self.targets = getattr(dataset, 'targets', None)
        self.root = getattr(dataset, 'root', None)
        self.class_to_idx = getattr(dataset, 'class_to_idx', None)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, binary_label = self.dataset[index]
        aux_label = self.generator_label if int(binary_label) == 1 else self.ignore_index
        return image, binary_label, aux_label


def _normal_classes(opt):
    classes = getattr(opt, 'classes', [])
    if isinstance(classes, str):
        return [c for c in classes.split(',') if c]
    return [c for c in classes if c]


# 获取数据集，要根据不同的需求进行修改
'''
def get_dataset(opt):
    dset_lst = []
    for cls in opt.classes:
        root = opt.dataroot + '/' + cls
        dset = dataset_folder(opt, root)
        dset_lst.append(dset)
    return torch.utils.data.ConcatDataset(dset_lst)
'''


def get_dataset(opt):
    classes = _normal_classes(opt)
    classes = sorted(os.listdir(opt.dataroot)) if len(classes) == 0 else classes
    # 如果类文件夹中没有 '0_real' 和 '1_fake'，会对每个类单独加载数据集，并将它们合并返回
    # 如果类文件夹中包含 '0_real' 和 '1_fake'，则直接对整个根目录加载数据集
    if '0_real' not in classes or '1_fake' not in classes:
        dset_lst = []
        use_generator_aux = getattr(opt, 'isTrain', False) and (
            getattr(opt, 'use_generator_aux', False) or getattr(opt, 'use_generator_adv', False)
        )
        if use_generator_aux:
            opt.generator_classes = classes
            opt.num_generator_classes = len(classes)
        for generator_index, cls in enumerate(classes):
            root = opt.dataroot + '/' + cls
            dset = dataset_folder(opt, root)
            if use_generator_aux:
                dset = GeneratorAuxDataset(dset, generator_index)
            dset_lst.append(dset)
        return torch.utils.data.ConcatDataset(dset_lst)
    opt.num_generator_classes = 0
    return dataset_folder(opt, opt.dataroot)


def get_bal_sampler(dataset):
    targets = []
    for d in dataset.datasets:
        targets.extend(d.targets)

    ratio = np.bincount(targets)
    w = 1. / torch.tensor(ratio, dtype=torch.float)
    sample_weights = w[targets]
    sampler = WeightedRandomSampler(weights=sample_weights,
                                    num_samples=len(sample_weights))
    return sampler


def create_dataloader(opt):
    # 是否打乱数据集
    shuffle = not opt.serial_batches if (opt.isTrain and not opt.class_bal) else False
    dataset = get_dataset(opt)
    sampler = get_bal_sampler(dataset) if opt.class_bal else None

    data_loader = torch.utils.data.DataLoader(dataset,
                                              batch_size=opt.batch_size,
                                              shuffle=shuffle,
                                              sampler=sampler,
                                              num_workers=int(opt.num_threads),
                                              drop_last=opt.drop_last)
    return data_loader
