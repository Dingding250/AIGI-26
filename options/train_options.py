from .base_options import BaseOptions


class TrainOptions(BaseOptions):
    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        parser.add_argument('--earlystop_epoch', type=int, default=15)
        parser.add_argument('--data_aug', action='store_true', help='if specified, perform additional data augmentation (photometric, blurring, jpegging)')
        parser.add_argument('--optim', type=str, default='adam', help='optim to use [sgd, adam]')
        parser.add_argument('--new_optim', action='store_true', help='new optimizer instead of loading the optim state')
        parser.add_argument('--loss_freq', type=int, default=100, help='frequency of showing loss on tensorboard')
        parser.add_argument('--continue_train', action='store_true', help='continue training: load the latest model')
        parser.add_argument('--finetune_path', type=str, default='', help='checkpoint path used to initialize model weights')
        parser.add_argument('--last_epoch', type=int, default=-1, help='starting epoch count for scheduler intialization')
        parser.add_argument('--train_split', type=str, default='train', help='train, val, test, etc')
        parser.add_argument('--val_split', type=str, default='val', help='train, val, test, etc')
        parser.add_argument('--niter', type=int, default=201, help='total epoches')
        parser.add_argument('--beta1', type=float, default=0.9, help='momentum term of adam')
        parser.add_argument('--lr', type=float, default=0.0002, help='initial learning rate for adam')
        parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay for optimizer')
        parser.add_argument('--clip_grad', type=float, default=1.0, help='max grad norm; <=0 disables clipping')
        parser.add_argument('--use_generator_aux', type=str2bool, default=False, help='use generator/category auxiliary classification during training')
        parser.add_argument('--generator_aux_weight', type=float, default=0.05, help='weight for generator auxiliary classification loss')
        parser.add_argument('--use_generator_adv', type=str2bool, default=False, help='make binary features less generator-specific with adversarial generator loss')
        parser.add_argument('--generator_adv_weight', type=float, default=0.02, help='weight for adversarial generator classification loss')
        parser.add_argument('--generator_adv_warmup_steps', type=int, default=2000, help='linearly warm up adversarial generator loss')

        parser.add_argument("--kd", default=True, type=str2bool)
        parser.add_argument("--kd_weight", default=1, type=int)
        # parser.add_argument('--model_path')
        # parser.add_argument('--no_resize', action='store_true')
        # parser.add_argument('--no_crop', action='store_true')

        self.isTrain = True
        return parser


def str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    elif v.lower() in ("true", "yes", "on", "y", "t", "1"):
        return True
    elif v.lower() in ("false", "no", "off", "n", "f", "0"):
        return False
    else:
        return bool(v)
