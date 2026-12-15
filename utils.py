import math
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, FuncFormatter
from pymgrid.envs import DiscreteMicrogridEnv, ContinuousMicrogridEnv


def check_time_series_lengths(modules):
    """
    Checks if all the time series within a list of modules have the same length.

    Parameters
    ----------
    modules : array-like
        The modules that define the microgrid.

    Returns
    -------
    bool
        True if all time series have the same length, False otherwise.
    """
    time_series_lengths = []

    for module in modules:
        if isinstance(module, tuple):
            module = module[1]
        if hasattr(module, 'time_series'):
            time_series_lengths.append(module.time_series.shape[0])

    time_series_lengths = np.array(time_series_lengths)

    return np.all(time_series_lengths == time_series_lengths[0])


def create_environment(type_environment, modules, observation_keys, loss_load_cost=10, overgeneration_cost=2):
    """
    Creates a simulated environment based on the specified type and microgrid.

    Parameters
    ----------
    type_environment : str
        The type of environment, either 'discrete' or 'continuous'.
    modules : array-like
        The modules that define the microgrid.
    observation_keys : list of str
        Keys of the observation variables to include in the observation space.
    loss_load_cost : float, optional
        Cost per unit of unmet demand (default: 10).
    overgeneration_cost : float, optional
        Cost per unit of excess generation (default: 2).

    Returns
    -------
    environment : DiscreteMicrogridEnv or ContinuousMicrogridEnv
        The created environment object.
    number_of_observations : int
        The number of observations available in the environment's observation space.
    number_of_actions : int or gym.spaces.Box
        The number of actions available in the environment's action space.

    Raises
    ------
    ValueError
        If the shapes of the time_series of the modules do not have the same values.
    ValueError
        If the `type_environment` is neither 'discrete' nor 'continuous'.
    """
    # Check if all modules that have a time_series attribute have the same number of values
    if not check_time_series_lengths(modules):
        raise ValueError("Not all the time series have the same values in some of the modules")

    # Create the specific environment
    if type_environment == 'discrete':
        environment = DiscreteMicrogridEnv(
            modules=modules,
            loss_load_cost=loss_load_cost,
            overgeneration_cost=overgeneration_cost,
            observation_keys=observation_keys
        )
        number_of_actions = environment.action_space.n
    elif type_environment == 'continuous':
        environment = ContinuousMicrogridEnv(
            modules=modules,
            loss_load_cost=loss_load_cost,
            overgeneration_cost=overgeneration_cost,
            observation_keys=observation_keys
        )
        number_of_actions = environment.action_space
    else:
        raise ValueError("Invalid type of environment. Must be 'discrete' or 'continuous'.")

    number_of_observations = environment.observation_space.shape[0]
    return environment, number_of_observations, number_of_actions


def print_total_reward_microgrid(microgrid_results, days_to_simulate, hours_per_day):
    """
    Print summary statistics (sum, mean, std, max, min) for the total reward of a microgrid simulation.

    Parameters
    ----------
    microgrid_results : dataframe-like
        The results object returned by the microgrid simulation. The function expects
        that microgrid_results contains a balance attribute or key such that
        microgrid_results.balance[0]['reward'] is a 1-D array-like (e.g. numpy
        array or pandas Series) of numeric reward values for each simulated timestep.
    days_to_simulate : int
        Number of days that were simulated.
    hours_per_day : int
        Number of hours (timesteps) per simulated day.

    Returns
    -------
    None
        This function prints summary statistics.
    """
    rewards = microgrid_results.balance[0]['reward']
    print(
        f"The total reward of the microgrid is: "
        f"{rewards.sum():.2f}"
    )
    print(
        f"There are {rewards.shape[0]} simulations "
        f"which corresponds to {days_to_simulate} days and a total of {hours_per_day} hours per day."
    )

    print(f"\tMean: {rewards.mean():.2f}")
    print(f"\tStd: {rewards.std():.2f}")
    print(f"\tMax: {rewards.max():.2f}")
    print(f"\tMin: {rewards.min():.2f}")


def plot_reward_per_month(microgrid_results, hours_per_day, title='Reward of microgrid per month'):
    """
    Plot monthly reward time series for a microgrid simulation.

    The function splits the full reward time series (taken from `microgrid_results.balance[0]['reward']`)
    into contiguous monthly chunks using a fixed calendar (January..December) and the provided
    `hours_per_day`.

    Parameters
    ----------
    microgrid_results : dataframe-like
        The results object returned by the microgrid simulation. The function expects that
        microgrid_results.balance[0]['reward'] is a 1-D array-like (e.g. numpy array or
        pandas Series) containing a reward value for each simulated timestep across the year.
    hours_per_day : int
        Number of timesteps per day (e.g. 24 for hourly simulations). Used to compute how many
        timesteps belong to each calendar month (`days_in_month * hours_per_day`).
    title : str, optional
        Overall figure title (default: 'Reward of microgrid per month').

    Returns
    -------
    None
        The function displays a Matplotlib figure.
    """
    days_in_month = [
        ('January', 31),
        ('February', 28),
        ('March', 31),
        ('April', 30),
        ('May', 31),
        ('June', 30),
        ('July', 31),
        ('August', 31),
        ('September', 30),
        ('October', 31),
        ('November', 30),
        ('December', 31)
    ]
    rewards = microgrid_results.balance[0]['reward']

    rewards_per_month = []
    start = 0
    for month, days in days_in_month:
        num_simulations = days * hours_per_day
        rewards_per_month.append((month, rewards[start : start + num_simulations]))
        start += num_simulations

    num_months = len(rewards_per_month)
    ncols = 3
    nrows = math.ceil(num_months / ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(25, 20),
        sharex=False, sharey=False
    )
    axes = axes.flatten()

    for i, rewards in enumerate(rewards_per_month):
        ax = axes[i]
        x = range(len(rewards[1]))
        ax.plot(x, rewards[1])
        ax.set_title(rewards[0], fontsize=15)
        ax.set_xlabel('Step', fontsize=10)
        ax.set_ylabel('Reward', fontsize=10)
        ax.grid(True)

    for j in range(num_months, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle(title, fontsize=20)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def plot_csv(csv_file, title="DQN Scenario 0. Total reward", xlabel="Episode", ylabel="Total Reward"):
    """
    Plot two-column CSV data (Step vs Value) as a simple line chart.

    The function expects a CSV file with at least two columns named "Step" and "Value".

    Parameters
    ----------
    csv_file : str or pathlib.Path
        Path to the CSV file to read. The CSV must contain columns named "Step" and "Value".
    title : str, optional
        Title for the plot (default is "DQN Scenario 0. Total reward").
    xlabel : str, optional
        Label for the x-axis (default is "Episode").
    ylabel : str, optional
        Label for the y-axis (default is "Total Reward").

    Returns
    -------
    None
        The function displays a Matplotlib figure.
    """
    # Read file
    df = pd.read_csv(csv_file)

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(df["Step"], df["Value"])
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)

    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=False))
    plt.ticklabel_format(style='plain', axis='y')

    plt.show()


def info_energy(microgrid_results):
    """
    Extract a subset of energy-related columns from microgrid results.

    The function selects the following variables (tuple format: (component, index, variable)):
      - ('load', 0, 'load_current')
      - ('pv', 0, 'renewable_used')
      - ('battery', 0, 'discharge_amount')
      - ('battery', 0, 'charge_amount')
      - ('grid', 0, 'grid_import')
      - ('grid', 0, 'grid_export')

    Parameters
    ----------
    microgrid_results : dataframe-like
        The results object returned by the microgrid simulation.

    Returns
    -------
    pandas.DataFrame
        A new DataFrame containing only the selected energy-related columns, in the
        same column MultiIndex format and order as specified in `wanted_columns`.
    """
    wanted_columns = [
        ('load', 0, 'load_current'),
        ('pv', 0, 'renewable_used'),
        ('battery', 0, 'discharge_amount'),
        ('battery', 0, 'charge_amount'),
        ('grid', 0, 'grid_import'),
        ('grid', 0, 'grid_export'),
        # ('genset', 0, 'genset_production'),
    ]

    new_df = microgrid_results[wanted_columns]

    return new_df


def plot_energy_used(microgrid_results, ini, end):
    """
    Plot energy flows (demand, PV used, battery charge/discharge, grid import/export)
    for a microgrid simulation over a slice of timesteps.

    The function extracts a subset of energy-related variables using info_energy()
    and draws a multi-line time series plot where loads (formatted as positive on the y-axis labels)
    and exports (formatted as negative values on the y-axis) are shown.

    A set of vertical dotted lines are drawn for hourly visual reference and a vertical
    separator is drawn between days.

    Parameters
    ----------
    microgrid_results : dataframe-like
        The results object returned by the microgrid simulation.
    ini : int
        Start row index (inclusive) for the time window to plot.
    end : int
        End row index (exclusive) for the time window to plot.

    Returns
    -------
    None
        The function displays a Matplotlib figure.
    """
    base_date = datetime(2025, 1, 1)
    start_day = (ini // 24) + 1
    end_day = (end // 24)

    date_1 = base_date + timedelta(days=start_day - 1)
    date_2 = base_date + timedelta(days=end_day - 1)

    dataframe_energy = info_energy(microgrid_results[ini:end]).reset_index()

    plt.figure(figsize=(12, 5))

    plt.plot(dataframe_energy.index, -1 * dataframe_energy[('load', 0, 'load_current')], label='Energy Demand', color='red')
    plt.plot(dataframe_energy.index, dataframe_energy[('pv', 0, 'renewable_used')] - dataframe_energy[('battery', 0, 'charge_amount')], label='PV Used', color='green')
    plt.plot(dataframe_energy.index, -dataframe_energy[('battery', 0, 'charge_amount')], label='Battery Charge', color='orange', linestyle='--')
    plt.plot(dataframe_energy.index, dataframe_energy[('battery', 0, 'discharge_amount')], label='Battery Discharge', color='purple')
    plt.plot(dataframe_energy.index, dataframe_energy[('grid', 0, 'grid_import')], label='Grid Import', color='blue')
    plt.plot(dataframe_energy.index, -dataframe_energy[('grid', 0, 'grid_export')], label='Grid Export', color='black', linestyle='--')
    # plt.plot(dataframe_energy.index, dataframe_energy[('genset', 0, 'genset_production')], label='Generator Production', color='teal')

    # Set the negative y-axis values as positive
    def positive_formatter(x, pos):
        return f'{abs(x):.0f}'
    formatter = FuncFormatter(positive_formatter)
    plt.gca().yaxis.set_major_formatter(formatter)

    # Vertical lines to indicate each hour
    plt.vlines(
        dataframe_energy.index,
        ymin=-max(dataframe_energy[('battery', 0, 'charge_amount')]),
        ymax=max(-1 * dataframe_energy['load', 0, 'load_current']),
        color='lightgray', linestyle='dotted', zorder=-1
    )
    # Vertical line that separates the days
    plt.vlines(
        23,
        ymin=-max(dataframe_energy[('battery', 0, 'charge_amount')]),
        ymax=max(-1 * dataframe_energy['load', 0, 'load_current']),
        color='dimgray', linestyle='dotted', zorder=-1
    )

    plt.title(
        f"System Energy Flow from {date_1.day} {date_1.strftime('%B')} to {date_2.day} {date_2.strftime('%B')}"
    )
    plt.xlabel('Hours')
    plt.ylabel('Energy (kWh)')
    plt.grid(True)

    plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1))

    plt.tight_layout()  # Automatically adjust parameters so the plot fits in the figure
    plt.show()


def plot_action_taken(microgrid_results, ini, end):
    """
    Plot the actions taken by the agent in a microgrid simulation over a slice of timesteps.
    Supports both discrete environments (`('action', 0)`) and continuous environments (`'converted_action'`).

    Parameters
    ----------
    microgrid_results : dataframe-like
        The results object returned by the microgrid simulation containing either an
        `('action', 0)` column (discrete) or `'converted_action'` columns (continuous).
    ini : int
        Start row index (inclusive) for the time window to plot.
    end : int
        End row index (exclusive) for the time window to plot.

    Returns
    -------
    None
        The function displays a Matplotlib figure.
    """
    base_date = datetime(2025, 1, 1)
    start_day = (ini // 24) + 1
    end_day = (end // 24)

    date_1 = base_date + timedelta(days=start_day - 1)
    date_2 = base_date + timedelta(days=end_day - 1)

    top_cols = microgrid_results.columns.get_level_values(0)
    dataframe_actions = microgrid_results[ini:end].reset_index(drop=True)
    plt.figure(figsize=(12, 3.5))

    if 'action' in top_cols:
        plt.scatter(dataframe_actions.index, dataframe_actions['action', 0], marker='o', color='blue', label='Discrete Action')
        plt.vlines(
            dataframe_actions.index,
            ymin=min(dataframe_actions['action', 0]),
            ymax=max(dataframe_actions['action', 0]),
            color='lightgray', linestyle='dotted', zorder=-1
        )
        plt.ylim([-0.2, 11.2])
        plt.yticks(np.arange(0, 12, 1))
        plt.ylabel('Action')
    elif 'converted_action' in top_cols:
        conv_df = dataframe_actions['converted_action']
        if isinstance(conv_df.columns, pd.MultiIndex):
            conv_df = conv_df.droplevel(0, axis=1)
        for col in conv_df.columns:
            plt.plot(conv_df.index, conv_df[col], marker='o', markersize=3.5, linewidth=1.5, label=str(col))
        plt.ylim([-0.05, 1.05])
        plt.grid(True, linestyle='dotted', alpha=0.7)
        plt.ylabel('Normalized Action')
    else:
        raise KeyError("No 'action' or 'converted_action' columns found in microgrid_results.")

    plt.xlabel('Hours')
    plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1))
    plt.title(
        f"Actions Taken in the System from {date_1.day} {date_1.strftime('%B')} to {date_2.day} {date_2.strftime('%B')}"
    )
    plt.tight_layout()
    plt.show()

