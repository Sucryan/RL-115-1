from duelingdqn_agent_atari import AtariDQNAgent
import torch
import random
import numpy as np
if __name__ == '__main__':
    # 固定隨機種子，確保結果可重現
    SEED = 318
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    # my hyperparameters, you can change it as you like
    config = {
		"gpu": True,
		# 這邊沒必要一億次 -> 1000萬就差不多
		"training_steps": 1e7,
		"gamma": 0.99,
		"batch_size": 32,
		"eps_min": 0.1,
		"warmup_steps": 20000,
		"eps_decay": 1000000,
		"eval_epsilon": 0.00,
		"replay_buffer_capacity": 100000,
        # log可以相應的跟env去改
		"logdir": 'log/inference/Dueling_DQN/MsPacman-v5/',
		"update_freq": 4,
        # 用來設定target_net更新的頻率
		"update_target_freq": 10000,
		"learning_rate": 0.0000625,
        "eval_interval": 100,
        "eval_episode": 1,
        # 一開始訓練pacman比較簡單
		"env_id": 'ALE/MsPacman-v5',
		"mode": 'human'
	}
    agent = AtariDQNAgent(config)
    agent.load("/home/sucryan/Desktop/RL/Lab2/Question/log/Dueling_DQN/MsPacman-v5-1/model_9941143_3778.pth")
    # 設定 gym 環境 seed，確保開場畫面固定
    agent.env.reset(seed=SEED)
    agent.test_env.reset(seed=SEED)
    agent.evaluate()