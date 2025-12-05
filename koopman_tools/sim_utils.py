import numpy as np
from scipy.integrate import solve_ivp


# Duffing oscillator: double well
# delta: damping
# alpha & beta: potential shape (alpha < 0, beta > 0 ensures a double-well)
# gamma: forcing amplitude (chaos appears around γ ≈ 0.2 – 0.4)
# omega: driving frequency
def duffing_double_well(t, state, delta=0.2, alpha=-1.2, beta=0.9, gamma=0.3, omega=1.2, noise=0.2):
    x, v = state
    x += noise * np.random.randn()
    dxdt = v
    dvdt = -delta * v - alpha * x - beta * x**3 + gamma * np.cos(omega * t)
    return [dxdt, dvdt]


def generate_duffing_data(params, n_steps, dt=0.5, noise_std=0.0, seed_number=42):
    """
    Generates snapshot pairs (X, Y) for the EDMD algorithm.
    """

    burn_steps = 1000

    print("Generating snapshot data...")
    # Set up initial conditions uniformly distributed in [-2, 2] x [-2, 2]
    np.random.seed(seed_number)
    # np.random.seed(seed=int(time.time()))

    initial_condition = np.random.uniform(-2.0, 2.0, (1, 2)).flatten() # Flatten to make it 1-dimensional

    t_span = [0, (n_steps+burn_steps) * dt]
    t_eval = np.linspace(t_span[0], t_span[1], (n_steps+burn_steps) + 1)

    # Integrate the ODE
    sol = solve_ivp(
        lambda t, y: duffing_double_well(t, y, **params),
        t_span,
        initial_condition,
        t_eval=t_eval,
        dense_output=True
    )

    x_traj = sol.y.T
    x_traj_copy = x_traj.copy()
    x_traj_copy[:,0] += noise_std * np.random.randn(*x_traj_copy[:,0].shape)

    return x_traj_copy[burn_steps:,0], sol.t[burn_steps:]


#def lorenz_system(t, xyz, sigma=10, rho=28, beta=8/3):
def lorenz_system(t, xyz, sigma=10, rho=32, beta=8/3):
    """Defines the Lorenz attractor dynamics."""
    x, y, z = xyz
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]


def generate_lorenz_data(n_steps, dt=0.1, seed_number=42):
    """
    Generates snapshot pairs (X, Y) for the EDMD algorithm.
    """

    print("Generating snapshot data...")
    # Set up initial conditions uniformly distributed in [-2, 2] x [-2, 2]
    # np.random.seed(42) # for reproducibility
    np.random.seed(seed_number)
    # np.random.seed(seed=int(time.time()))

    burn_steps = 100

    x0 = [0, 1, 1.05] # Initial condition

    t_span = [0, (n_steps+burn_steps) * dt]
    t_eval = np.linspace(t_span[0], t_span[1], (n_steps+burn_steps) + 1)

    # Generate a single long trajectory
    sol = solve_ivp(lorenz_system, t_span, x0, t_eval=t_eval, dense_output=True)
    data = sol.y[0,:]


    noise_std = 0.0
    # noise_std = 0.1

    x_traj = sol.y.T
    x_traj_copy = x_traj.copy()
    x_traj_copy[:,0] += noise_std * np.random.randn(*x_traj_copy[:,0].shape)

    return x_traj_copy[burn_steps:,0], sol.t[burn_steps:]

