import numpy as np

import torch
import torch.nn as nn
from torchinfo import summary
from torch.distributions.normal import Normal
from torch.distributions.categorical import Categorical
from torch.distributions.beta import Beta


class DiscreteAgent(nn.Module):
  def __init__(self, envs, hidden_layers_critic, hidden_layers_actor, device, summary_batch_size):
    super(DiscreteAgent, self).__init__()
    # Get the imput and output dimensions for the critic and actor neural networks
    self.input_dim = int(np.array(envs.single_observation_space.shape).prod())
    self.action_dim = envs.single_action_space.n

    self.hidden_layers_critic = hidden_layers_critic
    self.hidden_layers_actor = hidden_layers_actor
    self.device = device

    self.summary_batch_size = summary_batch_size

    self.critic = self.create_critic_model().to(device)

    self.actor = self.create_actor_model().to(device)


  def create_critic_model(self):
    layers = []

    # Input layer
    layer = nn.Linear(self.input_dim, self.hidden_layers_critic[0])
    # Initialize weights and bias
    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
    nn.init.constant_(layer.bias, val=0.0)
    layers.append(layer)
    layers.append(nn.Tanh())

    # Hidden layers
    for in_size, out_size in zip(self.hidden_layers_critic, self.hidden_layers_critic[1:]):
      layer = nn.Linear(in_size, out_size)
      # Initialize weights and bias
      nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
      nn.init.constant_(layer.bias, val=0.0)
      layers.append(layer)
      layers.append(nn.Tanh())

    # Outpur layer
    layer = nn.Linear(self.hidden_layers_critic[-1], 1)
    # Initialize weights and bias
    nn.init.orthogonal_(layer.weight, gain=1.0)
    nn.init.constant_(layer.bias, val=0.0)
    layers.append(layer)

    critic_model = nn.Sequential(*layers)

    return critic_model

  def create_actor_model(self):
    layers = []

    # Input layer
    layer = nn.Linear(self.input_dim, self.hidden_layers_actor[0])
    # Initialize weights and bias
    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
    nn.init.constant_(layer.bias, val=0.0)
    layers.append(layer)
    layers.append(nn.Tanh())

    # Hidden layers
    for in_size, out_size in zip(self.hidden_layers_actor, self.hidden_layers_actor[1:]):
      layer = nn.Linear(in_size, out_size)
      # Initialize weights and bias
      nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
      nn.init.constant_(layer.bias, val=0.0)
      layers.append(layer)
      layers.append(nn.Tanh())

    # Outpur layer
    layer = nn.Linear(self.hidden_layers_actor[-1], self.action_dim)
    # Initialize weights and bias
    nn.init.orthogonal_(layer.weight, gain=0.01)
    nn.init.constant_(layer.bias, val=0.0)
    layers.append(layer)

    actor_model = nn.Sequential(*layers)

    return actor_model

  def get_value(self, x):
    return self.critic(x)

  def get_action_normal_distribution(self, x):
    # Get the mean for the Normal distribution of the action
    logits = self.actor(x)
    # Get the Categorical distribution of the action
    return Categorical(logits=logits)

  def sample_action_and_probability(self, x, action=None):
    action_dist = self.get_action_normal_distribution(x)
    # Sample the action and their distribution
    if action is None:
      action = action_dist.sample()
    log_prob = action_dist.log_prob(action)

    return action, log_prob

  def get_entropy(self, x):
    action_dist = self.get_action_normal_distribution(x)
    return action_dist.entropy()

  def print_summary(self):
    print("\033[1m" + "Critic model summary:" + "\033[0;0m")
    print(summary(self.critic, input_size=(self.summary_batch_size, self.input_dim)))
    print("\033[1m" + "\nActor(mean) model summary:" + "\033[0;0m")
    print(summary(self.actor, input_size=(self.summary_batch_size, self.input_dim)))

  def predict_test(self, x):
    action_dist = self.get_action_normal_distribution(x)
    action = action_dist.sample()
    return action



class ContinuousAgent(nn.Module):
  def __init__(self, envs, hidden_layers_critic, hidden_layers_actor, device, summary_batch_size):
    super(ContinuousAgent, self).__init__()
    # Get the imput and output dimensions for the critic and actor neural networks
    self.input_dim = int(np.array(envs.single_observation_space.shape).prod())
    self.action_dim = int(np.prod(envs.single_action_space.shape))

    self.hidden_layers_critic = hidden_layers_critic
    self.hidden_layers_actor = hidden_layers_actor
    self.device = device

    self.summary_batch_size = summary_batch_size

    self.critic = self.create_critic_model().to(device)

    self.actor = self.create_actor_model().to(device)

    # El parámetro beta es independiente del estado (Descomentar para usar Beta)
    #self.beta = nn.Parameter(torch.zeros(self.action_dim, device=device))

  def create_critic_model(self):
    mlp_layers = []
    in_size = self.input_dim
    
    for out_size in self.hidden_layers_critic:
        layer = nn.Linear(in_size, out_size)
        nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
        nn.init.constant_(layer.bias, val=0.0)
        
        mlp_layers.append(layer)
        mlp_layers.append(nn.Tanh())
        in_size = out_size
        
    feature_extractor = nn.Sequential(*mlp_layers)
    
    head = nn.Linear(self.hidden_layers_critic[-1], 1)
    nn.init.orthogonal_(head.weight, gain=1.0)
    nn.init.constant_(head.bias, val=0.0)
    
    critic_model = nn.Sequential(feature_extractor, head)
    return critic_model

  def create_actor_model(self):
    mlp_layers = []
    in_size = self.input_dim
    
    for out_size in self.hidden_layers_actor:
        layer = nn.Linear(in_size, out_size)
        nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
        nn.init.constant_(layer.bias, val=0.0)
        
        mlp_layers.append(layer)
        mlp_layers.append(nn.Tanh())
        in_size = out_size
        
    actor_shared = nn.Sequential(*mlp_layers)

    # Output layer for Mean (media de la distribución Gaussiana pura, sin acotar)
    alpha_linear = nn.Linear(self.hidden_layers_actor[-1], self.action_dim)
    nn.init.orthogonal_(alpha_linear.weight, gain=0.01)
    nn.init.constant_(alpha_linear.bias, val=0.0)
    alpha_head = nn.Sequential(alpha_linear, nn.Softplus())

    beta_linear = nn.Linear(self.hidden_layers_actor[-1], self.action_dim)
    nn.init.orthogonal_(beta_linear.weight, gain=0.01)
    nn.init.constant_(beta_linear.bias, val=0.0)
    beta_head = nn.Sequential(beta_linear, nn.Softplus())

    actor_model = nn.ModuleDict({
        'shared': actor_shared,
        'alpha': alpha_head,
        'beta': beta_head
    })

    return actor_model

  def get_value(self, x):
    return self.critic(x)

  def get_action_normal_distribution(self, x):
    features = self.actor['shared'](x)
    
    # La media es dependiente del estado
    mean = self.actor['mean'](features)
    
    # La desviación estándar es independiente del estado
    action_std = torch.exp(self.log_std)

    action_dist = Normal(loc=mean, scale=action_std)
    return action_dist

  def get_action_beta_distribution(self, x):
    features = self.actor['shared'](x)
    
    # alpha es dependiente del estado (predicho por la red)
    # Ya lleva el Softplus internamente. Sumamos 1.0 para α > 1
    alpha = self.actor['alpha'](features) + 1.0
    
    # beta es independiente del estado (nn.Parameter global)
    # Aplicamos Softplus y sumamos 1.0 para β > 1
    beta_param = self.actor['beta'](features) + 1.0

    action_dist = Beta(concentration1=alpha, concentration0=beta_param)
    return action_dist

  def sample_action_and_probability(self, x, action=None):
    action_dist = self.get_action_beta_distribution(x)
    # Sample the action and their distribution
    if action is None:
      action = action_dist.sample()
    log_prob = action_dist.log_prob(action).sum(axis=1)

    return action, log_prob

  def get_entropy(self, x):
    action_dist = self.get_action_beta_distribution(x)
    return action_dist.entropy().sum(axis=1)

  def evaluate_action(self, x, action):
    action_dist = self.get_action_beta_distribution(x)
    log_prob = action_dist.log_prob(action).sum(axis=1)
    entropy = action_dist.entropy().sum(axis=1)
    value = self.critic(x)
    return log_prob, entropy, value

  def print_summary(self):
    print("\033[1m" + "Critic model summary:" + "\033[0;0m")
    print(summary(self.critic, input_size=(self.summary_batch_size, self.input_dim)))
    print("\033[1m" + "\nActor(shared) model summary:" + "\033[0;0m")
    print(summary(self.actor['shared'], input_size=(self.summary_batch_size, self.input_dim)))
    print("\033[1m" + "\nActor(alpha) head summary:" + "\033[0;0m")
    print(summary(self.actor['alpha'], input_size=(self.summary_batch_size, self.hidden_layers_actor[-1])))
    print(f"\n\033[1mActor beta (State-Independent Parameter):\033[0;0m {self.beta.shape}")

  def predict_test(self, x):
    action_dist = self.get_action_beta_distribution(x)
    # En test, usamos la media de la distribución Beta
    action = action_dist.mean
    return action
