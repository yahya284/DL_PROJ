from app.simulation.policies.Policy import Policy
from app.simulation.envs.Env import Env
import gymnasium as gym
from sb3_contrib import MaskablePPO
import numpy as np

class ChildPolicy(Policy):
    """
    Reinforcement learning policy based on Maskable PPO.

    This policy is designed for customer scheduling problems and
    supports action masking during inference.

    Attributes:
        model (MaskablePPO | None): Trained PPO model.
    """
    def __init__(self, policy_name):
        """
        Initialize the policy.

        Args:
            policy_name (str): Name of the policy.
        """
        super().__init__(policy_name)
        self.model = None

    def learn(self, scenario, total_timesteps, verbose):
        """
        Train the PPO policy on the Child environment.

        The network architecture is sized to handle relatively large
        customer queues.

        Args:
            scenario: Simulation scenario configuration.
            total_timesteps (int): Number of training steps.
            verbose (int): Verbosity level for SB3.
        """
        learning_env = gym.make("Child_Env", mode=Env.MODE.TRAIN, scenario=scenario)
        
        policy_kwargs = dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256])
        )

        self.model = MaskablePPO(
            "MlpPolicy", 
            learning_env, 
            verbose=verbose,
            learning_rate=3e-4, 
            n_steps=2048,       
            batch_size=128,    
            gamma=0.99,         
            policy_kwargs=policy_kwargs 
        )
        
        print(f"Entraînement lancé sur {total_timesteps} steps...")
        self.model.learn(total_timesteps=total_timesteps)
        print("Entraînement terminé.")

    def _predict(self, obs, info):
        """
        Predict the next action.

        Uses deterministic inference and supports action masking.

        Args:
            obs (np.ndarray): Observation vector.
            info (dict | None): Additional environment info containing
                                the action mask.

        Returns:
            int: Selected action index.
        """
        if self.model is None:
            return 10
        
        action_mask = info.get("action_mask", None)
        
        action, _ = self.model.predict(obs, action_masks=action_mask, deterministic=True)

        return int(action)