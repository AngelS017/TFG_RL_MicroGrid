import numpy as np

import torch
import torch.nn as nn
from torchinfo import summary
from torch.distributions.categorical import Categorical
from torch.distributions.beta import Beta


class DiscreteAgent(nn.Module):
    """
    Actor-Critic neural network architecture for discrete action spaces in PPO,
    parameterizing a Categorical policy distribution and a state-value function V(s).

    Parameters
    ----------
    envs : gym.vector.VectorEnv
        Vectorized environment instance providing observation and action space dimensions.
    hidden_layers_critic : list of int
        Number of units in each hidden layer of the Critic network.
    hidden_layers_actor : list of int
        Number of units in each hidden layer of the Actor network.
    device : torch.device
        Device (CPU or CUDA) where the networks are allocated.
    summary_batch_size : int
        Batch size used when printing the `torchinfo` model summary.
    """

    def __init__(self, envs, hidden_layers_critic, hidden_layers_actor, device, summary_batch_size):
        super(DiscreteAgent, self).__init__()
        # Get the input and output dimensions for the critic and actor neural networks
        self.input_dim = int(np.array(envs.single_observation_space.shape).prod())
        self.action_dim = envs.single_action_space.n

        self.hidden_layers_critic = hidden_layers_critic
        self.hidden_layers_actor = hidden_layers_actor
        self.device = device

        self.summary_batch_size = summary_batch_size

        self.critic = self.create_critic_model().to(device)
        self.actor = self.create_actor_model().to(device)

    def create_critic_model(self):
        """
        Build the Critic MLP with orthogonal initialization and Tanh activations.

        Returns
        -------
        torch.nn.Sequential
            The Critic neural network module.
        """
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

        # Output layer
        layer = nn.Linear(self.hidden_layers_critic[-1], 1)
        # Initialize weights and bias
        nn.init.orthogonal_(layer.weight, gain=1.0)
        nn.init.constant_(layer.bias, val=0.0)
        layers.append(layer)

        critic_model = nn.Sequential(*layers)

        return critic_model

    def create_actor_model(self):
        """
        Build the Actor MLP with orthogonal initialization and Tanh activations.

        Returns
        -------
        torch.nn.Sequential
            The Actor neural network module outputting action logits.
        """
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

        # Output layer
        layer = nn.Linear(self.hidden_layers_actor[-1], self.action_dim)
        # Initialize weights and bias
        nn.init.orthogonal_(layer.weight, gain=0.01)
        nn.init.constant_(layer.bias, val=0.0)
        layers.append(layer)

        actor_model = nn.Sequential(*layers)

        return actor_model

    def get_value(self, x):
        """
        Compute the state-value estimate V(s) for a batch of observations.

        Parameters
        ----------
        x : torch.Tensor
            Batch of state observations.

        Returns
        -------
        torch.Tensor
            Predicted state values.
        """
        return self.critic(x)

    def get_action_normal_distribution(self, x):
        """
        Construct the Categorical action distribution for a batch of observations.

        Parameters
        ----------
        x : torch.Tensor
            Batch of state observations.

        Returns
        -------
        torch.distributions.Categorical
            Categorical distribution parameterized by the Actor's logits.
        """
        # Get the logits for the Categorical distribution of the action
        logits = self.actor(x)
        # Get the Categorical distribution of the action
        return Categorical(logits=logits)

    def sample_action_and_probability(self, x, action=None):
        """
        Sample an action (if not provided) and compute its log-probability under the Categorical policy.

        Parameters
        ----------
        x : torch.Tensor
            Batch of state observations.
        action : torch.Tensor, optional
            Pre-sampled actions for which to evaluate log-probabilities during policy updates (default: None).

        Returns
        -------
        tuple of torch.Tensor
            Tuple containing `(action, log_prob)`.
        """
        action_dist = self.get_action_normal_distribution(x)
        # Sample the action and its distribution
        if action is None:
            action = action_dist.sample()
        log_prob = action_dist.log_prob(action)

        return action, log_prob

    def get_entropy(self, x):
        """
        Compute the Shannon entropy of the Categorical policy distribution.

        Parameters
        ----------
        x : torch.Tensor
            Batch of state observations.

        Returns
        -------
        torch.Tensor
            Policy entropy for each observation in the batch.
        """
        action_dist = self.get_action_normal_distribution(x)
        return action_dist.entropy()

    def print_summary(self):
        """
        Print the `torchinfo` architecture summary of the Critic and Actor models.

        Returns
        -------
        None
            Prints the model summaries to standard output.
        """
        print("\033[1m" + "Critic model summary:" + "\033[0;0m")
        print(summary(self.critic, input_size=(self.summary_batch_size, self.input_dim)))
        print("\033[1m" + "\nActor(mean) model summary:" + "\033[0;0m")
        print(summary(self.actor, input_size=(self.summary_batch_size, self.input_dim)))

    def predict_test(self, x):
        """
        Sample a discrete action for evaluation in test mode.

        Parameters
        ----------
        x : torch.Tensor
            Current state observation tensor.

        Returns
        -------
        torch.Tensor
            Selected discrete action.
        """
        action_dist = self.get_action_normal_distribution(x)
        action = action_dist.sample()
        return action


class ContinuousAgent(nn.Module):
    """
    Actor-Critic neural network architecture for bounded continuous action spaces [0, 1] in PPO.
    Uses a state-dependent Beta(alpha, beta) distribution with LayerNorm, SiLU activations,
    and input skip connections in both the Actor and Critic networks.

    Parameters
    ----------
    envs : gym.vector.VectorEnv
        Vectorized environment instance providing observation and action space dimensions.
    hidden_layers_critic : list of int
        Number of units in each hidden layer of the Critic network.
    hidden_layers_actor : list of int
        Number of units in each hidden layer of the Actor network.
    device : torch.device
        Device (CPU or CUDA) where the networks are allocated.
    summary_batch_size : int
        Batch size used when printing the `torchinfo` model summary.
    """

    def __init__(self, envs, hidden_layers_critic, hidden_layers_actor, device, summary_batch_size):
        super(ContinuousAgent, self).__init__()
        # Get the input and output dimensions for the critic and actor neural networks
        self.input_dim = int(np.array(envs.single_observation_space.shape).prod())
        self.action_dim = int(np.prod(envs.single_action_space.shape))

        self.hidden_layers_critic = hidden_layers_critic
        self.hidden_layers_actor = hidden_layers_actor
        self.device = device

        self.summary_batch_size = summary_batch_size

        self.critic = self.create_critic_model().to(device)
        self.actor = self.create_actor_model().to(device)

    def create_critic_model(self):
        """
        Build the Critic network with Kaiming initialization, LayerNorm, SiLU activations,
        and a normalized input skip connection concatenated before the linear value head.

        Returns
        -------
        torch.nn.ModuleDict
            ModuleDict containing `'shared'`, `'skip_connection'`, and `'head'`.
        """
        mlp_layers = []
        in_size = self.input_dim

        for out_size in self.hidden_layers_critic:
            layer = nn.Linear(in_size, out_size)
            nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu')
            nn.init.constant_(layer.bias, val=0.0)

            mlp_layers.append(layer)
            mlp_layers.append(nn.LayerNorm(out_size))
            mlp_layers.append(nn.SiLU())
            in_size = out_size

        feature_extractor = nn.Sequential(*mlp_layers)

        # Independent shortcut branch for the Critic
        skip_connection = nn.LayerNorm(self.input_dim)

        # Fusion: latent features + normalized observations
        head_in_dim = self.hidden_layers_critic[-1] + self.input_dim
        head = nn.Linear(head_in_dim, 1)
        nn.init.orthogonal_(head.weight, gain=1.0)
        nn.init.constant_(head.bias, val=0.0)

        critic_model = nn.ModuleDict({
            'shared': feature_extractor,
            'skip_connection': skip_connection,
            'head': head
        })
        return critic_model

    def create_actor_model(self):
        """
        Build the Actor network with Kaiming initialization, LayerNorm, SiLU activations,
        an input skip connection, and Sigmoid-bounded `alpha` and `beta` concentration heads.

        Returns
        -------
        torch.nn.ModuleDict
            ModuleDict containing `'shared'`, `'skip_connection'`, `'alpha'`, and `'beta'`.
        """
        mlp_layers = []
        in_size = self.input_dim

        for out_size in self.hidden_layers_actor:
            layer = nn.Linear(in_size, out_size)
            nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu')
            nn.init.constant_(layer.bias, val=0.0)

            mlp_layers.append(layer)
            mlp_layers.append(nn.LayerNorm(out_size))
            mlp_layers.append(nn.SiLU())
            in_size = out_size

        actor_shared = nn.Sequential(*mlp_layers)

        # Skip connection layer
        skip_connection = nn.LayerNorm(self.input_dim)

        # Output dimension for alpha and beta (concatenation)
        dim_output = self.hidden_layers_actor[-1] + self.input_dim

        # Output layer for Alpha
        alpha_linear = nn.Linear(dim_output, self.action_dim)
        nn.init.orthogonal_(alpha_linear.weight, gain=0.01)
        nn.init.constant_(alpha_linear.bias, val=0.0)
        alpha_head = nn.Sequential(alpha_linear, nn.Sigmoid())

        # Output layer for Beta
        beta_linear = nn.Linear(dim_output, self.action_dim)
        nn.init.orthogonal_(beta_linear.weight, gain=0.01)
        nn.init.constant_(beta_linear.bias, val=0.0)
        beta_head = nn.Sequential(beta_linear, nn.Sigmoid())

        actor_model = nn.ModuleDict({
            'shared': actor_shared,
            'skip_connection': skip_connection,
            'alpha': alpha_head,
            'beta': beta_head
        })

        return actor_model

    def get_value(self, x):
        """
        Compute the state-value estimate V(s) using the shared trunk and input skip connection.

        Parameters
        ----------
        x : torch.Tensor
            Batch of state observations.

        Returns
        -------
        torch.Tensor
            Predicted state values.
        """
        features = self.critic['shared'](x)
        skip_connection = self.critic['skip_connection'](x)
        features = torch.cat((features, skip_connection), dim=-1)
        value = self.critic['head'](features)
        return value

    def get_action_beta_distribution(self, x):
        """
        Construct the state-dependent Beta(alpha, beta) distribution with concentration
        parameters bounded in [1.0, 31.0] to guarantee unimodal bell-shaped or J-shaped densities.

        Parameters
        ----------
        x : torch.Tensor
            Batch of state observations.

        Returns
        -------
        torch.distributions.Beta
            Beta distribution for each continuous action dimension.
        """
        features = self.actor['shared'](x)

        skip_connection = self.actor['skip_connection'](x)
        features = torch.cat((features, skip_connection), dim=-1)

        alpha_raw = self.actor['alpha'](features) * 30.0 + 1.0
        beta_raw = self.actor['beta'](features) * 30.0 + 1.0

        action_dist = Beta(concentration1=alpha_raw, concentration0=beta_raw, validate_args=False)
        return action_dist

    def sample_action_and_probability(self, x, action=None):
        """
        Sample a continuous action in (0, 1) (if not provided) and compute its joint log-probability.

        Parameters
        ----------
        x : torch.Tensor
            Batch of state observations.
        action : torch.Tensor, optional
            Pre-sampled actions for which to evaluate log-probabilities during policy updates (default: None).

        Returns
        -------
        tuple of torch.Tensor
            Tuple containing `(action, log_prob)` where `log_prob` is summed across action dimensions.
        """
        action_dist = self.get_action_beta_distribution(x)
        # Sample the action and its distribution
        if action is None:
            action = action_dist.sample()
        log_prob = action_dist.log_prob(action).sum(axis=1)

        return action, log_prob

    def get_entropy(self, x):
        """
        Compute the differential entropy of the Beta distribution summed across action dimensions.

        Parameters
        ----------
        x : torch.Tensor
            Batch of state observations.

        Returns
        -------
        torch.Tensor
            Joint differential entropy for each observation in the batch.
        """
        action_dist = self.get_action_beta_distribution(x)
        return action_dist.entropy().sum(axis=1)

    def evaluate_action(self, x, action):
        """
        Jointly evaluate the log-probability, entropy, and state value for a batch of observations and actions.

        Parameters
        ----------
        x : torch.Tensor
            Batch of state observations.
        action : torch.Tensor
            Batch of continuous actions to evaluate.

        Returns
        -------
        tuple of torch.Tensor
            Tuple containing `(log_prob, entropy, value)`.
        """
        action_dist = self.get_action_beta_distribution(x)
        log_prob = action_dist.log_prob(action).sum(axis=1)
        entropy = action_dist.entropy().sum(axis=1)
        value = self.get_value(x)
        return log_prob, entropy, value

    def print_summary(self):
        """
        Print the `torchinfo` architecture summary of the Critic and Actor sub-modules.

        Returns
        -------
        None
            Prints the sub-module summaries to standard output.
        """
        critic_head_dim = self.hidden_layers_critic[-1] + self.input_dim
        actor_head_dim = self.hidden_layers_actor[-1] + self.input_dim
        print("\033[1m" + "Critic(shared) model summary:" + "\033[0;0m")
        print(summary(self.critic['shared'], input_size=(self.summary_batch_size, self.input_dim)))
        print("\033[1m" + "\nCritic(head) model summary:" + "\033[0;0m")
        print(summary(self.critic['head'], input_size=(self.summary_batch_size, critic_head_dim)))
        print("\033[1m" + "\nActor(shared) model summary:" + "\033[0;0m")
        print(summary(self.actor['shared'], input_size=(self.summary_batch_size, self.input_dim)))
        print("\033[1m" + "\nActor(alpha) head summary:" + "\033[0;0m")
        print(summary(self.actor['alpha'], input_size=(self.summary_batch_size, actor_head_dim)))
        print("\033[1m" + "\nActor(beta) head summary:" + "\033[0;0m")
        print(summary(self.actor['beta'], input_size=(self.summary_batch_size, actor_head_dim)))

    @torch.inference_mode()
    def predict_test(self, x):
        """
        Compute the deterministic continuous action for testing using the mode of the Beta distribution.

        Parameters
        ----------
        x : torch.Tensor
            Current state observation tensor.

        Returns
        -------
        torch.Tensor
            Deterministic continuous action tensor in [0, 1].
        """
        action_dist = self.get_action_beta_distribution(x)
        # In testing, use the mode (maximum probability peak) of the Beta distribution
        action = torch.nan_to_num(action_dist.mode, nan=0.5)
        return action
