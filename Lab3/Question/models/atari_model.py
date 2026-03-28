import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

class AtariNet(nn.Module):
    def __init__(self, num_classes=4, init_weights=True):
        super(AtariNet, self).__init__()
        # [B, 4, 84, 84] -> [B, 32, 20, 20] -> [B, 64, 9, 9] -> [B, 64, 7, 7]
        self.cnn = nn.Sequential(nn.Conv2d(4, 32, kernel_size=8, stride=4),
                                        nn.ReLU(True),
                                        nn.Conv2d(32, 64, kernel_size=4, stride=2),
                                        nn.ReLU(True),
                                        nn.Conv2d(64, 64, kernel_size=3, stride=1),
                                        nn.ReLU(True)
                                        )
        # For Actor
        # [B, 64, 7, 7] ->(Flatten) [B, 7*7*64] -> [B, 512] -> [B, num_classes]
        self.action_logits = nn.Sequential(nn.Linear(7*7*64, 512),
                                        nn.ReLU(True),
                                        nn.Linear(512, num_classes)
                                        )
        # For Critic
        # [B, 64, 7, 7] ->(Flatten) [B, 7*7*64] -> [B, 512] -> [B, 1]
        self.value = nn.Sequential(nn.Linear(7*7*64, 512),
                                        nn.ReLU(True),
                                        nn.Linear(512, 1)
                                        )

        if init_weights:
            self._initialize_weights()

    def forward(self, x, eval=False, a=[]):
        x = x.float() / 255.
        x = self.cnn(x)
        # 從dim=1開始flatten
        # [B, 64, 7, 7] -> [B, 7*7*64]
        x = torch.flatten(x, start_dim=1)
        value = self.value(x)
        # [B, 1] -> [B]，僅移除最後一維，避免 B=1 時變成 scalar
        value = value.squeeze(-1)
        # logits存的是每個動作的score
        logits = self.action_logits(x)
        # Categorical -> 把logits塞進去之後就有下面這些可以用
        # 它會讓你這個變數能夠去查 
        ## 1. sample -> 隨機選擇一個類別
        ## 2. log_prob -> 某個類別的機率對數
        ## 3. entropy -> 探索度
        ## 4. mode -> 機率最大的類別
        dist = Categorical(logits=logits)
        # 如果沒有提供action，則使用dist來sample
        no_action_provide = (len(a) == 0)
        ### TODO ###
        # Finish the forward function
        # Return action, action probability, value, entropy
        if no_action_provide:
                # 不需要sample, 因為我們在eval的時候直接抓argmax就好。
                ## 在Categorical, 會先把logits轉換成prob, 然後去call argmax得到機率最大的類別
                ### logits本來存的是score, 然後在Categorical中會轉換成對每個動作的probability
                action = dist.mode if eval else dist.sample()
                # 把剛剛在dist中做完softmax後的那個表拿出來，找看看你這個action在這個表中對應到的機率是多少，然後去取log
                log_prob = dist.log_prob(action)
        else:
            # 如果action不是tensor, 先轉成tensor
            if not torch.is_tensor(a):
                # 轉換完之後一樣塞進device, 給它dtype
                a = torch.as_tensor(a, device=logits.device,dtype=torch.long)
            # 不然就直接to device
            else:
                a = a.to(logits.device, dtype=torch.long)
            if a.dim() > 1:
                a = a.squeeze(-1)
            action = a
            # 把action塞進去dist, 去算log_prob -> 其實可以把63, 76行合併起來
            log_prob = dist.log_prob(action)
        # 探索度，就是entropy越大，越混亂，越小，越穩定
        entropy = dist.entropy()

        return action, log_prob, value, entropy

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
                


