import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 吃Tensor形狀(batch_size, 4, 84, 84), 4張的84x84灰階畫面。
# 吐(batch_size, 4) -> 吐出方向
class AtariNetDQN(nn.Module):
    def __init__(self, num_classes=4, init_weights=True):
        super(AtariNetDQN, self).__init__()
        self.cnn = nn.Sequential(nn.Conv2d(4, 32, kernel_size=8, stride=4),
                                        nn.ReLU(True),
                                        nn.Conv2d(32, 64, kernel_size=4, stride=2),
                                        nn.ReLU(True),
                                        nn.Conv2d(64, 64, kernel_size=3, stride=1),
                                        nn.ReLU(True)
                                        )
        # 透過cnn把特徵(512個)抓出來之後，flatten成答案 -> num_classes個
        # 也就是四個動作分別的Q-Value
        self.classifier = nn.Sequential(nn.Linear(7*7*64, 512),
                                        nn.ReLU(True),
                                        nn.Linear(512, num_classes)
                                        )

        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        x = x.float() / 255.
        x = self.cnn(x)
        x = torch.flatten(x, start_dim=1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0.0)

# For dueling dqn
# models/atari_model.py 內新增一個類別
class AtariNetDuelingDQN(nn.Module):
    def __init__(self, num_classes=4, init_weights=True):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(True)
        )
        self.feature_dim = 7 * 7 * 64

        # Value stream
        self.fc_v = nn.Sequential(
            nn.Linear(self.feature_dim, 512), nn.ReLU(True),
            # 他輸出的維度只有1 -> 因為每個state本身只有一個價值！
            nn.Linear(512, 1)
        )
        # Advantage stream
        self.fc_a = nn.Sequential(
            nn.Linear(self.feature_dim, 512), nn.ReLU(True),
            # 這邊則是設定num_classes，因為每個動作都各自有value
            nn.Linear(512, num_classes)
        )

        if init_weights:
            self._init_weights()
    
    # 這裡是Dueling的重點 -> V和A如何結合！
    def forward(self, x):
        x = x.float() / 255.
        f = self.cnn(x)
        f = torch.flatten(f, start_dim=1)
        # 輸入狀態分別送進fc_v, fc_a，得到兩種截然不同的value
        v = self.fc_v(f)                  # [B, 1]
        a = self.fc_a(f)                  # [B, A]
        a = a - a.mean(dim=1, keepdim=True)  # 把每個a都減去平均值。
        # 最後再把v和a加起來，得到Q-Value
        q = v + a                         # q 有A個維度。
        return q

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
