from duelingdqn_agent_atari import AtariDQNAgent

if __name__ == '__main__':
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
		"eval_epsilon": 0.01,
		"replay_buffer_capacity": 100000,
        # log可以相應的跟env去改
		"logdir": 'log/Dueling_DQN/MsPacman-v5-2/',
		"update_freq": 4,
        # 用來設定target_net更新的頻率
		"update_target_freq": 10000,
		"learning_rate": 0.0000625,
        "eval_interval": 100,
        "eval_episode": 5,
        # 一開始訓練pacman比較簡單
		"env_id": 'ALE/MsPacman-v5',
		"mode": 'rgb_array'
	}
    agent = AtariDQNAgent(config)
    agent.train()