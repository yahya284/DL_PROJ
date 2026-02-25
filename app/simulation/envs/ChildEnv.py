from app.simulation.envs.Env import Env
from app.domain.Customer import Customer
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class ChildEnv(Env):
    def __init__(self, mode, instance=None, scenario=None):
        self.max_queue_obs = 20
        self.max_appt_obs = 5
        self.MAX_TIME = 630.0
        self.unbearable_wait = 60
        self.unbearable_wait_appointment = 30
        self.appt_weight = 1.0 # Poids pour le terme RDV du reward
        self.walk_in_weight = 1.0 # Poids pour les clients sans RDV dans le reward
        self.step_abandonment_count = 0
        super().__init__(mode, instance, scenario)

### Spaces

    def _get_action_space(self):
        """
        Return the discrete action space.

        Actions correspond to selecting a customer in the queue,
        plus one HOLD action.

        Returns:
            spaces.Discrete: Action space of size max_queue_obs + 1.
        """
        return spaces.Discrete(self.max_queue_obs + 1)

    def _get_observation_space(self):
        """
        Build the observation space.

        Observations include:
        - normalized global time,
        - server remaining times,
        - queued customers features,
        - upcoming appointments features.

        Returns:
            spaces.Box: Continuous observation space.
        """
        total_size = 1 + self.c + (3 * self.max_queue_obs) + (2 * self.max_appt_obs)
        return spaces.Box(low=-1.0, high=5.0, shape=(total_size,), dtype=np.float32)

### Observation helpers

    def _get_sorted_customers(self):
        """
        Return waiting customers sorted by priority.

        Priority rule:
        1. Customers with appointment first
        2. Earlier arrival first

        Returns:
            list[Customer]: Sorted waiting customers.
        """
        waiting_list = list(self.customer_waiting.values())
        def sort_key(c):
            is_appt = c.id in self.appointments
            return (not is_appt, c.arrival_time)
        return sorted(waiting_list, key=sort_key)

    def _get_obs(self):
        """
        Build the environment observation vector.

        Observation structure:
        - global normalized time
        - per-server remaining service time
        - queue customer features
        - upcoming appointment features

        Returns:
            np.ndarray: Observation vector (float32).
        """
        waiting_customers, appointments, servers, end_of_service, selected_server_id, current_sim_time = self._get_state()
        obs = []
        obs.append(current_sim_time / self.max_sim_time) # Global time

        # Servers
        for s_id in range(self.c):
            remaining = max(0, end_of_service.get(s_id, 0) - current_sim_time)
            obs.append(min(2.0, remaining / 60.0))

        # Queue
        sorted_customers = self._get_sorted_customers()
        current_server_obj = self.servers[selected_server_id]

        for i in range(self.max_queue_obs):
            if i < len(sorted_customers):
                c = sorted_customers[i]
                wait_time = current_sim_time - c.arrival_time
                duration = current_server_obj.avg_service_time.get(c.task, 15.0)
                
                obs.append(min(2.0, wait_time / self.unbearable_wait))
                obs.append(min(2.0, duration / self.unbearable_wait))
                
                if c.id in appointments:
                    appt_time = appointments[c.id].time
                    rel_time = (current_sim_time - appt_time) / 30.0 
                    obs.append(np.clip(rel_time, -1.0, 1.0))
                else:
                    obs.append(-1.0)
            else:
                obs.extend([-1.0, -1.0, -1.0])

        # Appointments
        upcoming = sorted([a for a in appointments.values() if a.time >= current_sim_time], key=lambda x: x.time)
        for i in range(self.max_appt_obs):
            if i < len(upcoming):
                time_to_appt = (upcoming[i].time - current_sim_time)
                duration = current_server_obj.avg_service_time.get(upcoming[i].task_id, 15.0)
                obs.extend([min(2.0, time_to_appt / 60.0), min(2.0, duration / 60.0)])
            else:
                obs.extend([2.0, -1.0])

        return np.array(obs, dtype=np.float32)

    def step(self, action):
        """
        Execute one environment step.

        Adds custom penalties on top of the base environment:
        - queue pressure penalty,
        - abandonment penalty,
        - end-of-episode unserved penalty.

        Args:
            action (int): Selected action.

        Returns:
            tuple: (obs, reward, terminated, truncated, info)
        """
        self.step_abandonment_count = 0
        
        # Pressure
        queue_penalty = len(self.customer_waiting) * 0.01 
        
        obs, reward, terminated, truncated, info = super().step(action)
        if info is None: info = {}

        reward -= queue_penalty

        # Abandonment
        if self.step_abandonment_count > 0:
            penalty = self.step_abandonment_count * 1.0 
            reward -= penalty

        # Finally:
        if terminated or truncated:
            unserved_count = len(self.customer_waiting)
            if unserved_count > 0:
                reward -= (unserved_count * 1.0)

        return obs, reward, terminated, truncated, info

    def increase_customer_abandonment_count(self):
        """
        Increment abandonment counter for the current step.
        """
        super().increase_customer_abandonment_count()
        self.step_abandonment_count += 1

### Reward shaping

@staticmethod
    def _appointment_compliance_reward(t_dif: float) -> float:
        """
        Compute smooth reward based on appointment punctuality.

        Args:
            t_dif (float): actual_start_time - appointment_time.
                           Negative means early.

        Returns:
            float: Reward component in [0, 1].
        """
        # More than 60 minutes early
        if t_dif <= -60.0:
            return 0.0

        # Early but not too early: smooth ramp from 0 (at -60) to 1 (at -3)
        elif -60.0 < t_dif < -3.0:
            x = (t_dif + 60.0) / 57.0
            return (1.0 - np.cos(np.pi * x)) / 2.0

        # On time (within [-3, 3])
        elif -3.0 <= t_dif <= 3.0:
            return 1.0

        # Late but not too late: smooth ramp from 1 (at 3) to 0 (at 60)
        elif 3.0 < t_dif <= 30.0:
            x = (t_dif - 3.0) / 27.0
            return (1.0 + np.cos(np.pi * x)) / 2.0

        else: # More than 60 minutes late
            return 0.0

    def _get_valid_reward(self, customer: Customer) -> float:
        """
        Compute reward for serving a valid customer.

        Strategy:
        - Appointment customers → punctuality reward
        - Walk-ins → waiting-time-based reward

        Args:
            customer (Customer): Served customer.

        Returns:
            float: Reward value.
        """
        reward = 0.5 # Base reward (J'ai fait une action utile)
        
        # Appointment Logic
        if customer.id in self.appointments:
            appt_time = self.appointments[customer.id].time
            t_dif = self.system_time - appt_time
            
            reward+= self._appointment_compliance_reward(t_dif) * self.appt_weight
        
        # Walk-in Logic
        else:
            wait_time = self.system_time - customer.arrival_time
            if wait_time < 15:
                reward += 2.0 * self.walk_in_weight
            elif wait_time < 45:
                reward += 1.0 * self.walk_in_weight
            else:
                reward += 0.1 * self.walk_in_weight
            
        return reward

    def _get_invalid_action_reward(self) -> float:
        """
        Penalty for invalid action.

        Returns:
            float: Negative reward.
        """
        return -0.5

    def _get_hold_action_number(self):
        """
        Index of the HOLD action.

        Returns:
            int: HOLD action index.
        """
        return self.max_queue_obs

    def action_masks(self):
        """
        Compute valid action mask for the current state.

        Returns:
            np.ndarray: Boolean mask over actions.
        """
        mask = np.zeros(self.max_queue_obs + 1, dtype=bool)
        sorted_customers = self._get_sorted_customers()
        current_server = self.current_working_server
        
        can_serve_anyone = False
        
        for i in range(self.max_queue_obs):
            if i < len(sorted_customers):
                customer = sorted_customers[i]
                if current_server.avg_service_time.get(customer.task, 0) > 0:
                    mask[i] = True
                    can_serve_anyone = True
        
        if can_serve_anyone:
            mask[self.max_queue_obs] = False
        else:
            mask[self.max_queue_obs] = True
            
        return mask

    def _get_customer_from_action(self, action) -> Customer:
        """
        Map action index to customer.

        Args:
            action (int): Action index.

        Returns:
            Customer | None: Selected customer or None for HOLD.
        """
        if action == self.max_queue_obs: return None
        sorted_customers = self._get_sorted_customers()
        
        if action < len(sorted_customers): 
            return sorted_customers[action]
        
        return None