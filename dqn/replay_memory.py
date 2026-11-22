import torch


class ReplayMemory:
    """
    Circular experience replay buffer stored directly on the target PyTorch device
    for off-policy Deep Q-Network (DQN) training.

    Parameters
    ----------
    number_of_observations : int
        Dimension of the state/observation vector.
    memory_size : int
        Maximum number of transitions stored in the circular buffer.
    device : torch.device
        Device (CPU or CUDA) where the pre-allocated tensors are stored.
    """

    def __init__(self, number_of_observations, memory_size, device):
        self.number_of_observations = number_of_observations
        self.memory_size = memory_size
        self.device = device
        self.pos = 0

        self.states = torch.zeros((memory_size, number_of_observations), dtype=torch.float32, device=device)
        self.states_next = torch.zeros((memory_size, number_of_observations), dtype=torch.float32, device=device)
        self.actions = torch.zeros(memory_size, dtype=torch.int32, device=device)
        self.rewards = torch.zeros(memory_size, dtype=torch.float32, device=device)
        self.terminal_states = torch.zeros(memory_size, dtype=torch.bool, device=device)

    def store_transition(self, state, action, reward, state_next, terminal_state):
        """
        Store a single transition tuple (s, a, r, s', done) at the current buffer position.

        Parameters
        ----------
        state : torch.Tensor
            Current state observation tensor.
        action : int
            Discrete action taken at the current state.
        reward : float
            Reward received after executing the action.
        state_next : torch.Tensor
            Next state observation tensor.
        terminal_state : torch.Tensor or bool
            Whether the transition reached a terminal state.

        Returns
        -------
        None
            Updates the replay buffer in place.
        """
        idx = self.pos

        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.states_next[idx] = state_next
        self.terminal_states[idx] = terminal_state

        self.pos = (self.pos + 1) % self.memory_size

    def sample_memory(self, batch_size):
        """
        Uniformly sample a random minibatch of transitions from the populated buffer.

        Parameters
        ----------
        batch_size : int
            Number of transitions to sample.

        Returns
        -------
        tuple of torch.Tensor
            Tuple containing `(states, actions, rewards, states_next, terminal_states)`.
        """
        batch = torch.randint(0, self.pos, (batch_size,), device=self.device)

        states = self.states[batch]
        actions = self.actions[batch]
        rewards = self.rewards[batch]
        states_next = self.states_next[batch]
        terminal_states = self.terminal_states[batch]

        return states, actions, rewards, states_next, terminal_states

    def get_memory_usage(self):
        """
        Compute the total memory footprint in bytes of all pre-allocated buffer tensors.

        Returns
        -------
        int
            Total memory usage in bytes.
        """
        total_bytes = 0

        tensors_to_check = {
            "states": self.states,
            "states_next": self.states_next,
            "actions": self.actions,
            "rewards": self.rewards,
            "terminal_states": self.terminal_states
        }

        for _, tensor in tensors_to_check.items():
            tensor_bytes = tensor.element_size() * tensor.nelement()
            total_bytes += tensor_bytes

        return total_bytes
