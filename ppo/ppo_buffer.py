import torch


class PPORolloutBuffer:
    """
    On-policy rollout buffer for storing trajectories collected across vectorized
    environments during each PPO rollout phase.

    Parameters
    ----------
    num_steps : int
        Number of rollout steps collected per environment before each policy update.
    num_envs : int
        Number of parallel vectorized environments.
    observation_space : gym.Space
        Observation space of the vectorized environment.
    action_space : gym.Space
        Action space of the vectorized environment.
    device : torch.device
        Device (CPU or CUDA) where the rollout tensors are allocated.
    """

    def __init__(self, num_steps, num_envs, observation_space, action_space, device):
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.observation_space = observation_space
        self.action_space = action_space
        self.device = device
        self.pos = 0

        self.observations = torch.zeros((num_steps, num_envs) + observation_space.shape, device=device)
        self.actions = torch.zeros((num_steps, num_envs) + action_space.shape, device=device)
        self.log_probs = torch.zeros((num_steps, num_envs), device=device)
        self.rewards = torch.zeros((num_steps, num_envs), device=device)
        self.dones = torch.zeros((num_steps, num_envs), device=device)
        self.values = torch.zeros((num_steps, num_envs), device=device)

    def store(self, observation, action, log_prob, reward, done, value):
        """
        Store a single timestep of vectorized environment transitions into the buffer.

        Parameters
        ----------
        observation : torch.Tensor
            Current observation tensor across all environments.
        action : torch.Tensor
            Actions sampled by the agent for the current observation.
        log_prob : torch.Tensor
            Logarithmic probability of the sampled actions under the current policy.
        reward : numpy.ndarray or torch.Tensor
            Rewards returned by the vectorized environments.
        done : torch.Tensor
            Termination flags for the current observation.
        value : torch.Tensor
            Critic value estimates for the current observation.

        Returns
        -------
        None
            Updates the rollout buffer in place.
        """
        idx = self.pos

        self.observations[idx] = observation
        self.actions[idx] = action
        self.log_probs[idx] = log_prob
        self.rewards[idx] = torch.tensor(reward, device=self.device)
        self.dones[idx] = done
        self.values[idx] = value

        self.pos = (self.pos + 1) % self.num_steps

    def plot_buffer(self):
        """
        Print the contents of all tensors stored in the rollout buffer.

        Returns
        -------
        None
            Prints the buffer tensors to standard output.
        """
        print("Observations:\n", self.observations)
        print("Actions:\n", self.actions)
        print("Log Probs:\n", self.log_probs)
        print("Rewards:\n", self.rewards)
        print("Dones:\n", self.dones)
        print("Values:\n", self.values)
