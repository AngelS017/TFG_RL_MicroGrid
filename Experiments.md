# Experiments for improvement PPO Continuous


## Test 1: escenario_22_continuos_mlp_independent-beta_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * independent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final linear layers (alpha)
* Other techniques applied: 
    * 1 lr for actor (alpha) and critic
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final linear layers (alpha)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.95
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 2: escenario_22_continuos_mlp_independent-beta_v2_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * independent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final linear layers (alpha)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.95
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 3: escenario_22_continuos_mlp_independent-beta_v3_beta
* Distribution: Beta
* Architecture:
    * mlp
    * independent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final linear layers (alpha)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.95
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 4: escenario_22_continuos_mlp_dependent-beta_v4_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.95
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 5: escenario_22_continuos_mlp_dependent-beta_v5_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.95
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 6: escenario_22_continuos_mlp_dependent-beta_v6_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * LinearLR apply (end_factor=0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.95
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 7: escenario_22_continuos_mlp_dependent-beta_v7_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * LinearLR apply (end_factor=0.1)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.95
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 8: escenario_22_continuos_mlp_dependent-beta_v8_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 9: escenario_22_continuos_mlp_dependent-beta_v9_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 10: escenario_22_continuos_mlp_dependent-beta_v10_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 11: escenario_22_continuos_mlp_dependent-beta_v11_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply torch.clamp(max=5.0) + 1.0 to the result of alpha and beta for Variance Clipping (to make sure the agent explore) 
      and the certainty of >= 0
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 12: escenario_22_continuos_mlp_dependent-beta_v12_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.005
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 13: escenario_22_continuos_mlp_dependent-beta_v13_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply torch.clamp(max=50.0) + 1.0 to the result of alpha and beta for Variance Clipping (to make sure the agent explore) 
      and the certainty of >= 0
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 14: escenario_22_continuos_mlp_dependent-beta_v14_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 15: escenario_22_continuos_mlp_dependent-beta_v15_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 16: escenario_22_continuos_mlp_dependent-beta_v16_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.005
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = None
    * learning_rate_actor = 0.0001
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 17: escenario_22_continuos_mlp_dependent-beta_v17_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 18: escenario_22_continuos_mlp_dependent-beta_v18_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 19: escenario_22_continuos_mlp_dependent-beta_v19_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 2_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 20: escenario_22_continuos_mlp_dependent-beta_v20_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
    * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 21: escenario_22_continuos_mlp_dependent-beta_v21_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
    * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0001
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 22: escenario_22_continuos_mlp_dependent-beta_v22_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
    * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.005
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0001
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 23: escenario_22_continuos_mlp_dependent-beta_v23_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
    * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 24: escenario_22_continuos_mlp_dependent-beta_v24_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
    * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0001
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 25: escenario_22_continuos_mlp_dependent-beta_v25_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 26: escenario_22_continuos_mlp_dependent-beta_v26_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization) momentum=0.001
    * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
    * substitute the original RunningMeanStd for exponential moving average with  momentum=0.05
    * apply FixUnboundedObsWrapper (EMA with momentum=0.001 to normalize unbounded observations like net_load) with momentum=0.001
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 27: escenario_22_continuos_mlp_dependent-beta_v27_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 28: escenario_22_continuos_mlp_dependent-beta_v28_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * apply StretchedBoundaryActionWrapper (eps=0.02) instead of ClipAction
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 29: escenario_22_continuos_mlp_dependent-beta_v29_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.1
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 30: escenario_22_continuos_mlp_dependent-beta_v30_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 31: escenario_22_continuos_mlp_dependent-beta_v31_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 32: escenario_22_continuos_mlp_dependent-beta_v32_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=1.0) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 33: escenario_22_continuos_mlp_dependent-beta_v33_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.5) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 34: escenario_22_continuos_mlp_dependent-beta_v34_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.1) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 35: escenario_22_continuos_mlp_dependent-beta_v35_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.constant_(alpha_linear.bias, val=5.0) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 36: escenario_22_continuos_mlp_dependent-beta_v36_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.constant_(alpha_linear.bias, val=7.0) in final Linear layers (alpha + beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 37: escenario_22_continuos_mlp_dependent-beta_v37_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.constant_(alpha_linear.bias, val=0.0) in final hidden layers Actor and Critic
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 38: escenario_22_continuos_mlp_dependent-beta_v38_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 39: escenario_22_continuos_mlp_dependent-beta_v39_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 40: escenario_22_continuos_mlp_dependent-beta_v40_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5   

## Test 41: escenario_22_continuos_mlp_dependent-beta_v41_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * 2 separate optimizers; Cosine Annealing scheduler (eta_min = lr * 0.1) and gradient clipping exclusively on the Actor (Critic trains unclipped with constant lr)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 42: escenario_22_continuos_mlp_dependent-beta_v42_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * 2 separate optimizers, decoupled gradient clipping for both Actor and Critic, and Cosine Annealing scheduler (eta_min = lr * 0.1) exclusively on the Actor (Critic trains with constant lr)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5   

## Test 43: escenario_22_continuos_mlp_dependent-beta_v43_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * 2 separate optimizers and decoupled gradient clipping for both Actor and Critic (without Cosine Annealing)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5   

## Test 44: escenario_22_continuos_mlp_dependent-beta_v44_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * without gradient clipping (clip_grad_norm_ disabled)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = None (disabled)

## Test 45: escenario_22_continuos_mlp_dependent-beta_v45_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [512, 256]
    * hidden_layers_actor = [512, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 46: escenario_22_continuos_mlp_dependent-beta_v46_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate)
    * skip connection in the Critic Network
    * add linear + norm + silu layer after skip connection concatenation and before beta/alpha or critic heads
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead only one every update
    * apply the normalization for all the batch instead of every minibatch in the policy update
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 47: escenario_22_continuos_mlp_dependent-beta_v47_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead only one every update
    * apply the normalization for all the batch instead of every minibatch in the policy update
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 30 (alpha/beta * 30 + 1.0)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 48: escenario_22_continuos_mlp_dependent-beta_v48_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * modified forecast_horizon to 0 instead of 23 in load, grid, and pv modules (disabling the 24h daily forecast observations)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results:
    * Total reward in test:  -70,673,246.04755962
    * Mean reward in test:  -8,068.643229542142

## Test 49: escenario_22_continuos_mlp_dependent-beta_v49_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * modified forecast_horizon to 0 instead of 23 in load, grid, and pv modules (disabling the 24h daily forecast observations)
* Hyperparameters:
    * hidden_layers_critic = [128, 128]
    * hidden_layers_actor = [128, 128]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 50: escenario_22_continuos_mlp_dependent-beta_v50_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * modified forecast_horizon to 0 instead of 23 in load, grid, and pv modules (disabling the 24h daily forecast observations)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.90
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results:
    * Total reward in test:  -64,808,229.85824777
    * Mean reward in test:  -7,399.044395278887

## Test 51: escenario_22_continuos_mlp_dependent-beta_v51_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * keep standard forecast_horizon = 23 in load, grid, and pv modules (full 24h daily forecast observations) to compare against gamma = 0.99 (Test 40)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.90
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5

## Test 52: escenario_22_continuos_mlp_dependent-beta_v52_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * set intermediate forecast_horizon = 5 in load, grid, and pv modules (short-term forecast of 6 hours into the future)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.90
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results:
    * Total reward in test:  -66,218,964.12557158
    * Mean reward in test:  -7,560.105505830755

## Test 53: escenario_22_continuos_mlp_dependent-beta_v53_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * apply SlackBusWrapper in make_env_continuous and make_env_continuous_test:
        * dynamic SOC-aware battery power limits and zero-point calibration (0 kW at 0.5525)
        * genset operational threshold coupling (turns off production when status < 0.5 or requested power < running_min_production)
        * grid Slack Bus analytical power balancing (P_grid = P_net_load - P_genset - P_battery) eliminating unforced loss of load and overgeneration
    * modified forecast_horizon to 0 instead of 23 in load, grid, and pv modules (disabling the 24h daily forecast observations, identical to Test 48 except for SlackBusWrapper)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.99
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results:
    * Total reward in test: -45,267,613.12
    * Mean reward in test: -5,168.13


## Test 54: escenario_22_continuos_mlp_dependent-beta_v54_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * apply SlackBusWrapper in make_env_continuous and make_env_continuous_test:
        * dynamic SOC-aware battery power limits and zero-point calibration (0 kW at 0.5525)
        * genset operational threshold coupling (turns off production when status < 0.5 or requested power < running_min_production)
        * grid Slack Bus analytical power balancing (P_grid = P_net_load - P_genset - P_battery) eliminating unforced loss of load and overgeneration
    * modified forecast_horizon to 5 instead of 23 in load, grid, and pv modules (short-term forecast of 6 hours into the future)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.90
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results:
    * Total reward in test: -44,937,006.04850774
    * Mean reward in test: -5,130.380870933639


## Test 55: escenario_22_continuos_mlp_dependent-beta_v55_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * apply new and corrected SlackBusWrapper in make_env_continuous and make_env_continuous_test:
        * reduced agent action space from 4 to 2 active actions [a_batt, a_gen] in [0, 1], eliminating the phantom grid action (avoiding PPO log_prob pollution) and unifying genset control
        * battery neutral zero point (0 kW) centered symmetrically at 0.50 (aligned with initial Beta distribution mean instead of 0.5525) and dynamic scaling over real available limits (max_production and max_consumption) eliminating gradient dead zones
        * battery output action (a_batt_out) strictly synchronized with p_batt via to_normalized
        * unified continuous genset control: turned off when a_gen < 0.10, and continuously mapped to [genset_min_pwr, genset_max_pwr] for a_gen in [0.10, 1.0]
        * grid Slack Bus analytical power balancing (P_grid = P_net_load - P_genset - P_battery) normalized bidirectionally using grid.to_normalized within actual export/import limits
    * modified forecast_horizon to 5 instead of 23 in load, grid, and pv modules (short-term forecast of 6 hours into the future)
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.90
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.001
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results:
    * Total reward in test: -44,937,047.27884947
    * Mean reward in test: -5,130.385578131004


## Test 56: escenario_22_continuos_mlp_dependent-beta_v56_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * multiply the raw values of beta and alpha by 10 (alpha/beta * 10 + 1.0)
    * updated SlackBusWrapper to eliminate gradient dead zones and fix pymgrid's BatteryModule.reset() bug:
        * fixed pymgrid bug in reset() where battery._current_charge and battery._soc were not restored to init_charge / init_soc across episodes
        * mapped a_batt in [0, 1] directly across the physically useful range [-max_useful_chg, +max_useful_dis] without dead zones, where max_useful_chg = min(max_consumption, max(0.0, -net_load)) and max_useful_dis = min(max_production, max(0.0, net_load))
        * raised genset activation threshold to a_gen >= 0.50 to prevent accidental diesel generator firing
        * exposed info['env_action'] so test CSVs log all 4 real environment actions [battery, genset_status, genset_pwr, grid]
    * forecast_horizon = 5 in load, grid, and pv modules
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.90
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.01
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results:
    * Total reward in test: -44,295,138.90
    * Mean reward in test: -5,057.10


## Test 57: escenario_22_continuos_mlp_dependent-beta_v57_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
    * replaced nn.Softplus() with nn.Sigmoid() in alpha_head and beta_head
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * bounded Beta concentration parameters in [1.0, 31.0] via Sigmoid scaling (alpha/beta = Sigmoid(x) * 30.0 + 1.0)
    * changed deterministic test inference in predict_test from action_dist.mean to torch.nan_to_num(action_dist.mode, nan=0.5), allowing the agent to reach pure boundary actions 0.0 and 1.0 without mean-pulling bias
    * dead-zone-free SlackBusWrapper with BatteryModule.reset() fix
    * forecast_horizon = 5 in load, grid, and pv modules
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.95
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.005
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results:
    * Total reward in test: -44,203,866.24497468
    * Mean reward in test: -5,046.679557594995


## Test 58: escenario_22_continuos_mlp_dependent-beta_v58_beta
* Distribution: Beta (Mode-Concentration parameterization based on Petrazzini & Antonelo, "Proximal Policy Optimization with Continuous Bounded Action Space via the Beta Distribution")
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
    * nn.Sigmoid() in mode (alpha) and concentration (beta) heads
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * decoupled Mode m in [0, 1] and Concentration kappa = Sigmoid(x) * 30.0 + 2.0, computing alpha = m * (kappa - 2.0) + 1.0 and beta = (1.0 - m) * (kappa - 2.0) + 1.0
    * deterministic test inference using torch.nan_to_num(action_dist.mode, nan=0.5)
    * dead-zone-free SlackBusWrapper with BatteryModule.reset() fix
    * forecast_horizon = 5 in load, grid, and pv modules
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.95
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.005
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results:
    * Total reward in test: -44,210,076.00073361
    * Mean reward in test: -5,047.388514754396


## Test 59: escenario_22_continuos_mlp_dependent-beta_v59_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
    * nn.Sigmoid() in alpha_head and beta_head
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * bounded Beta concentration parameters in [1.0, 31.0] via Sigmoid scaling (alpha/beta = Sigmoid(x) * 30.0 + 1.0)
    * deterministic test inference using torch.nan_to_num(action_dist.mode, nan=0.5)
    * specialized SlackBusWrapper exploiting pymgrid's zero export tariff (price_export = 0.0 €/kWh across all 25 scenarios) and Time-Of-Use arbitrage:
        * when net_load < 0.0 (solar surplus): p_batt = -max_useful_chg (deterministic 100% capture of free solar surplus into the battery up to physical capacity limits, preventing 0.0 €/kWh grid export waste)
        * when net_load >= 0.0 (net demand): p_batt = a_batt * max_useful_dis (the RL Actor controls battery discharge in [0, max_useful_dis] to perform Time-Of-Use tariff arbitrage, holding battery charge during off-peak 0.08 €/kWh afternoon hours 14:00-17:00 and discharging during peak 0.11 €/kWh hours 17:00-24:00)
    * forecast_horizon = 5 in load, grid, and pv modules
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.95
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.005
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results (Beats RBC Baseline of -44,142,821.01 / -5,039.71 by +41,306.94 €):
    * Total reward in test: -44,101,514.0669153
    * Mean reward in test: -5,034.994185057119


## Test 60: escenario_22_continuos_mlp_dependent-beta_v60_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
    * nn.Sigmoid() in alpha_head and beta_head
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * bounded Beta concentration parameters in [1.0, 31.0] via Sigmoid scaling (alpha/beta = Sigmoid(x) * 30.0 + 1.0)
    * deterministic test inference using torch.nan_to_num(action_dist.mode, nan=0.5)
    * specialized SlackBusWrapper with deterministic solar surplus capture (net_load < 0.0) and RL-controlled Time-Of-Use battery discharge arbitrage (net_load >= 0.0)
    * exogenous baseline cost subtraction (differential reward shaping) in SafeScaleReward (subtract_baseline = True): subtracts the passive "Grid-Only / no-action" cost from the step reward during training (r_net = r_agent - r_passive = r_agent + C_grid_only(net_load)), removing the ~5,040 €/h exogenous load/PV variance so the Critic and GAE isolate the marginal economic value of battery and genset dispatch (improving Critic Explained Variance from ~0.89 to ~0.97)
    * forecast_horizon = 5 in load, grid, and pv modules
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.95
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.005
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results (Beats RBC Baseline of -44,142,821.01 / -5,039.71 by +91,486.39 €):
    * Total reward in test: -44,051,334.62015029
    * Mean reward in test: -5,029.2652837253445


## Test 61: escenario_22_continuos_mlp_dependent-beta_v61_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
    * nn.Sigmoid() in alpha_head and beta_head
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * bounded Beta concentration parameters in [1.0, 31.0] via Sigmoid scaling (alpha/beta = Sigmoid(x) * 30.0 + 1.0)
    * deterministic test inference using torch.nan_to_num(action_dist.mode, nan=0.5)
    * specialized SlackBusWrapper with deterministic solar surplus capture (net_load < 0.0) and RL-controlled Time-Of-Use battery discharge arbitrage (net_load >= 0.0)
    * StretchedBoundaryActionWrapper (eps = 0.05) over SlackBusWrapper: maps the interval [0.05, 0.95] of the Beta distribution linearly to [0.0, 1.0], eliminating the asymptotic Sigmoid/Beta tail so the agent can output exact 0.0 (100% battery hold in off-peak hours, increasing exact zero-discharge afternoon hours from 62.5% to 91.0%) and exact 1.0 (100% maximum discharge in peak hours)
    * exogenous baseline cost subtraction (differential reward shaping) in SafeScaleReward (subtract_baseline = True)
    * forecast_horizon = 5 in load, grid, and pv modules
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.95
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.005
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results (Beats RBC Baseline of -44,142,821.01 / -5,039.71 by +95,298.18 €, reaching 99.74% of the theoretical Time-Of-Use arbitrage ceiling):
    * Total reward in test: -44,047,522.82985715
    * Mean reward in test: -5,028.830098168415


## Test 62: escenario_22_continuos_mlp_dependent-beta_v62_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
    * nn.Sigmoid() in alpha_head and beta_head
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * bounded Beta concentration parameters in [1.0, 31.0] via Sigmoid scaling (alpha/beta = Sigmoid(x) * 30.0 + 1.0)
    * deterministic test inference using torch.nan_to_num(action_dist.mode, nan=0.5)
    * specialized SlackBusWrapper with deterministic solar surplus capture (net_load < 0.0), 5-hour PV forecast pre-solar reserve envelope (preserving SoC = 0.58 during evening/night when pv_horizon_4_5 <= 15,000 kW and unlocking full discharge down to min_capacity during morning high-CO2 peak hours when solar recharge enters the 5h horizon), and RL-controlled battery discharge arbitrage (net_load >= 0.0)
    * StretchedBoundaryActionWrapper (eps = 0.05) over SlackBusWrapper
    * exogenous baseline cost subtraction + battery opportunity cost (shadow price / water value = 0.086 €/kWh_int) in SafeScaleReward: r_shaped = r_agent + C_grid_only(net_load) - 0.086 * max(0, charge_before - charge_after), making battery discharge during off-peak hours (0.08 €/kWh -> ~0.072 €/kWh_int) strictly negative (-0.014 €/kWh_int < 0) and during peak hours (0.11 €/kWh -> ~0.095-0.103 €/kWh_int) strictly positive (> 0)
    * forecast_horizon = 5 in load, grid, and pv modules
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.95
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.005
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results (Beats RBC Baseline of -44,142,821.01 / -5,039.71 by +142,807.26 € and breaks through the pure tariff-only ceiling via morning high-CO2 arbitrage, reaching 95.31% of the global 8759h Perfect-Foresight LP Oracle):
    * Total reward in test: -44,000,013.749964945
    * Mean reward in test: -5,023.406068040295


## Test 63: escenario_22_continuos_mlp_dependent-beta_v63_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
    * nn.Sigmoid() in alpha_head and beta_head
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * bounded Beta concentration parameters in [1.0, 31.0] via Sigmoid scaling (alpha/beta = Sigmoid(x) * 30.0 + 1.0)
    * deterministic test inference using torch.nan_to_num(action_dist.mode, nan=0.5)
    * scenario-agnostic dynamic SlackBusWrapper: reads all module bounds (battery, genset, grid, pv) and PyMgrid action order dynamically in __init__ (zero hardcoded scenario constants), dynamically scales the pre-solar reserve capacity ((min_soc + 0.475 * (1 - min_soc)) * max_capacity) and the 4-5h PV horizon threshold (0.135 * max(pv_series) = 15,081.81 kW in Scenario 22)
    * StretchedBoundaryActionWrapper (eps = 0.05) over SlackBusWrapper
    * scenario-agnostic dynamic SafeScaleReward: automatically calibrates the battery opportunity cost (water value) per internal kWh from the scenario's off-peak grid import tariffs, CO2 intensity, battery efficiency, and wear cost (0.08582 €/kWh_int in Scenario 22) alongside exogenous baseline cost subtraction
    * forecast_horizon = 5 in load, grid, and pv modules
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.95
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.005
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results (New Best Model — First model below -44.00M €; beats RBC Baseline of -44,142,821.01 / -5,039.71 by +145,913.82 € and Test 62 by +3,106.56 €, reaching 95.62% of the global 8759h Perfect-Foresight LP Oracle):
    * Total reward in test: -43,996,907.189312465
    * Mean reward in test: -5,023.051397341302


## Test 64: escenario_22_continuos_mlp_dependent-beta_v64_beta
* Distribution: Beta
* Architecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
    * nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu') in all hidden layers Actor and Critic
    * skip connection between the input and the alpha and beta heads (LayerNorm + input + concatenate + linear layers for alpha and beta)
    * skip connection in the Critic Network
    * nn.Sigmoid() in alpha_head and beta_head
* Other techniques applied: 
    * 2 lr for actor (alpha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calculated advantages GAE per epoch in the learning process, instead of only one every update
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
    * substitute the original RunningMeanStd for exponential moving average with momentum=0.05
    * use LayerNorm + SiLU instead of Tanh in actor and critic networks
    * bounded Beta concentration parameters in [1.0, 31.0] via Sigmoid scaling (alpha/beta = Sigmoid(x) * 30.0 + 1.0)
    * deterministic test inference using torch.nan_to_num(action_dist.mode, nan=0.5)
    * ablation study: scenario-agnostic dynamic SlackBusWrapper with pre-solar overnight reserve DISABLED (use_presolar_reserve = False), allowing full battery discharge down to min_capacity (20% SoC) at any hour of the day
    * StretchedBoundaryActionWrapper (eps = 0.05) over SlackBusWrapper
    * scenario-agnostic dynamic SafeScaleReward with exogenous baseline cost subtraction + calibrated off-peak battery opportunity cost (0.08582 €/kWh_int in Scenario 22)
    * forecast_horizon = 5 in load, grid, and pv modules
* Hyperparameters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteps = 1_000_000
    * num_envs = 1
    * num_rollout_steps = 2048
    * num_epochs = 10
    * minibatch_size = 512
    * gamma = 0.95
    * gae_lambda = 0.9
    * normalize_advantages = True
    * clip_threshold = 0.2
    * entropy_loss_coefficient = 0.005
    * value_loss_coefficient = 0.5
    * target_kl_earlystop = 0.05
    * learning_rate_actor = 0.0003
    * learning_rate_critic = 0.0003
    * max_grad_norm = 0.5
* Results (Ablation without 58% pre-solar reserve — Beats RBC Baseline by +92,415.67 €, but loses -53,498.15 € vs Test 63 because with gamma = 0.95 the agent empties 95.3% of the battery during evening peak 17:00-23:00 instead of holding for the morning high-CO2 peak 05:00-13:00):
    * Total reward in test: -44,050,405.34242065
    * Mean reward in test: -5,029.159189681545







