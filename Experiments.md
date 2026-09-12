# Experiments for improvenment PPO Continuous


## Test 1: escenario_22_continuos_mlp_independent-beta_beta
* Distribution: Beta
* Arquitecture: 
    * mlp 
    * independent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) en capas lineares finale (alpha)
* Other technics apply: 
    * 1 lr for actor (aplha) and critic
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) en capas lineares finale (alpha)
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * independent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) en capas lineares finale (alpha)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture:
    * mlp
    * independent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) en capas lineares finale (alpha)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) en capas lineares finale (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) en capas lineares finale (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * LinearLR apply (end_factor=0)
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * LinearLR apply (end_factor=0.1)
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply toch.clamp(max=5.0) + 1.0 to the result of alpha and beta for Vartiance Clipping (to make sure the agent explore) 
      and the certainty of >= 0
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply toch.clamp(max=50.0) + 1.0 to the result of alpha and beta for Vartiance Clipping (to make sure the agent explore) 
      and the certainty of >= 0
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply VFN (Value Function Normalization)
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 2_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
    * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
    * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
    * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
    * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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
* Arquitecture: 
    * mlp 
    * dependent beta
    * nn.init.orthogonal_(alpha_linear.weight, gain=0.01) in final Linear layers (alpha + beta)
* Other technics apply: 
    * 2 lr for actor (aplha + beta) and critic
    * value loss only MSE not PPO style clipping
    * calcluated advantages GAE per epoch in the learning process, instead only one every updated
    * apply the normalization for all the batch instead for every mini batch in the updated policy
    * apply normalization to the observations
    * apply VFN (Value Function Normalization)
    * U-shape from Beta distribution modified (softplus() + 0.01 instead of + 1.0)
* Hyperparamters:
    * hidden_layers_critic = [256, 256]
    * hidden_layers_actor = [256, 256]
    * total_timesteeps = 1_000_000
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