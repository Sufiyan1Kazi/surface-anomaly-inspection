import os
from pathlib import Path
import torch.nn as nn
from yolox.exp import Exp as MyExp

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Exp(MyExp):
    def __init__(self):
        super().__init__()
        # yolox-nano model dimensions
        self.depth = 0.33
        self.width = 0.25
        self.input_size = (416, 416)
        self.random_size = (10, 20)
        self.test_size = (416, 416)
        self.mosaic_scale = (0.5, 1.5)
        self.mosaic_prob = 0.5
        self.enable_mixup = False

        # dataset and training params
        self.num_classes = 1
        self.data_dir = str(PROJECT_ROOT / "data" / "yolox_coco")
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"

        self.max_epoch = 80
        self.warmup_epochs = 3
        self.no_aug_epochs = 10
        self.eval_interval = 10
        self.data_num_workers = 2
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]

    def get_model(self, sublinear=False):
        def init_yolo(m):
            for layer in m.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eps = 1e-3
                    layer.momentum = 0.03

        if "model" not in self.__dict__:
            from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead

            in_channels = [256, 512, 1024]
            backbone = YOLOPAFPN(
                self.depth, self.width, in_channels=in_channels, act=self.act, depthwise=True
            )
            head = YOLOXHead(
                self.num_classes, self.width, in_channels=in_channels, act=self.act, depthwise=True
            )
            self.model = YOLOX(backbone, head)

        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        return self.model