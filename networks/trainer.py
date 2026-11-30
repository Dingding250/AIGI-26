import functools
import torch
import torch.nn as nn
from networks.base_model import BaseModel, init_weights
from networks.model_factory import create_model


class Trainer(BaseModel):
    def name(self):
        return 'Trainer'

    def __init__(self, opt):
        super(Trainer, self).__init__(opt)

        self.model = create_model(
            opt,
            num_classes=1,
            pretrained_for_new_train=not (not self.isTrain or opt.continue_train),
        )

        if self.isTrain:
            self.loss_fn = nn.BCEWithLogitsLoss()
            self.use_generator_aux = (
                getattr(opt, 'use_generator_aux', False)
                and getattr(opt, 'num_generator_classes', 0) > 0
            )
            self.generator_aux_weight = getattr(opt, 'generator_aux_weight', 0.2)
            self.use_generator_adv = (
                getattr(opt, 'use_generator_adv', False)
                and getattr(opt, 'num_generator_classes', 0) > 0
            )
            self.generator_adv_weight = getattr(opt, 'generator_adv_weight', 0.05)
            self.generator_adv_warmup_steps = getattr(opt, 'generator_adv_warmup_steps', 0)
            self.current_generator_adv_weight = 0.0
            self.generator_loss_fn = nn.CrossEntropyLoss() if self.use_generator_aux else None
            self.generator_adv_loss_fn = nn.CrossEntropyLoss() if self.use_generator_adv else None
            self.clip_grad = getattr(opt, 'clip_grad', 0.0)
            self.trainable_parameters = [p for p in self.model.parameters() if p.requires_grad]
            # initialize optimizers
            if opt.optim == 'adam':
                self.optimizer = torch.optim.AdamW(
                    self.trainable_parameters,
                    lr=opt.lr,
                    betas=(opt.beta1, 0.999),
                    weight_decay=getattr(opt, 'weight_decay', 0.0),
                )
            elif opt.optim == 'sgd':
                self.optimizer = torch.optim.SGD(
                    self.trainable_parameters,
                    lr=opt.lr,
                    momentum=0.0,
                    weight_decay=getattr(opt, 'weight_decay', 0.0),
                )
            else:
                raise ValueError("optim should be [adam, sgd]")

        if self.isTrain and getattr(opt, 'finetune_path', ''):
            self.load_finetune_networks(opt.finetune_path)
        elif not self.isTrain or opt.continue_train:
            self.load_networks(opt.epoch)
        self.model.to(self.device)

    def adjust_learning_rate(self, min_lr=1e-6):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] *= 0.9
            if param_group['lr'] < min_lr:
                return False
        self.lr = param_group['lr']
        print('*' * 25)
        print(f'Changing lr from {param_group["lr"] / 0.9} to {param_group["lr"]}')
        print('*' * 25)
        return True

    def _scheduled_generator_adv_weight(self):
        if not getattr(self, 'use_generator_adv', False):
            return 0.0
        warmup_steps = max(int(getattr(self, 'generator_adv_warmup_steps', 0)), 0)
        if warmup_steps == 0:
            return self.generator_adv_weight
        progress = min(float(self.total_steps) / float(warmup_steps), 1.0)
        return self.generator_adv_weight * progress

    def set_input(self, input):
        self.input = input[0].to(self.device)
        self.label = input[1].to(self.device).float()
        self.generator_label = input[2].to(self.device).long() if len(input) > 2 else None

    def forward(self):
        if self.isTrain and (getattr(self, 'use_generator_aux', False) or getattr(self, 'use_generator_adv', False)):
            outputs = self.model(self.input, return_aux=True)
            self.output = outputs[0]
            self.generator_output = outputs[1] if len(outputs) > 1 else None
            self.generator_adv_output = outputs[2] if len(outputs) > 2 else None
        else:
            self.output = self.model(self.input)
            self.generator_output = None
            self.generator_adv_output = None
        return self.output

    def get_loss(self):
        loss = self.loss_fn(self.output.squeeze(1), self.label)
        if (
            getattr(self, 'use_generator_aux', False)
            and self.generator_output is not None
            and self.generator_label is not None
        ):
            valid_aux = self.generator_label >= 0
            if valid_aux.any():
                loss = loss + self.generator_aux_weight * self.generator_loss_fn(
                    self.generator_output[valid_aux], self.generator_label[valid_aux]
                )
        if (
            getattr(self, 'use_generator_adv', False)
            and self.generator_adv_output is not None
            and self.generator_label is not None
        ):
            valid_adv = self.generator_label >= 0
            if valid_adv.any():
                loss = loss + self._scheduled_generator_adv_weight() * self.generator_adv_loss_fn(
                    self.generator_adv_output[valid_adv], self.generator_label[valid_adv]
                )
        return loss

    def optimize_parameters(self):
        self.forward()
        self.current_generator_adv_weight = self._scheduled_generator_adv_weight()
        self.loss_bce = self.loss_fn(self.output.squeeze(1), self.label)
        self.loss_generator = self.output.sum() * 0.0
        self.loss_generator_adv = self.output.sum() * 0.0
        if (
            getattr(self, 'use_generator_aux', False)
            and self.generator_output is not None
            and self.generator_label is not None
        ):
            valid_aux = self.generator_label >= 0
            if valid_aux.any():
                self.loss_generator = self.generator_loss_fn(
                    self.generator_output[valid_aux], self.generator_label[valid_aux]
                )
        if (
            getattr(self, 'use_generator_adv', False)
            and self.generator_adv_output is not None
            and self.generator_label is not None
        ):
            valid_adv = self.generator_label >= 0
            if valid_adv.any():
                self.loss_generator_adv = self.generator_adv_loss_fn(
                    self.generator_adv_output[valid_adv], self.generator_label[valid_adv]
                )
        self.loss_main = self.loss_bce + self.generator_aux_weight * self.loss_generator
        self.loss_total = (
            self.loss_bce
            + self.generator_aux_weight * self.loss_generator
            + self.current_generator_adv_weight * self.loss_generator_adv
        )
        self.optimizer.zero_grad()
        self.loss_total.backward()
        if self.clip_grad and self.clip_grad > 0:
            self.grad_norm = torch.nn.utils.clip_grad_norm_(self.trainable_parameters, self.clip_grad)
        self.optimizer.step()
        self.loss_bce = self.loss_bce.detach()
        self.loss_generator = self.loss_generator.detach()
        self.loss_generator_adv = self.loss_generator_adv.detach()
        self.loss_main = self.loss_main.detach()
        self.loss_total = self.loss_total.detach()
        self.loss = self.loss_main
