from app.data.Instance import Instance
from app.simulation.envs.Env import Env
import gymnasium as gym
from app.simulation.policies.PolicyEvaluation import PolicyEvaluation
# --- CHANGE 1: Import your custom Policy and Env ---
from app.simulation.policies.ChildPolicy import ChildPolicy
from app.simulation.envs.ChildEnv import ChildEnv 
import pandas as pd
from app.domain.Server import Server
from gymnasium.envs.registration import register
import os

root_path = "./instance_set"
# Ensure results directory exists
os.makedirs("./results/tmp/", exist_ok=True)

instance_set = range(50)
 
score = 0
NB_RUNS_INST = 1
is_valid = True

# --- CHANGE 2: Load your trained model ---
# Initialize your policy
model = ChildPolicy("MaskablePPO_Policy") 
# Load the trained weights (ensure 'ppo_maskable_child_policy.zip' is in your root folder)
# If your saved model has a different name, change it here.
try:
    model.model = model.load("ppo_maskable_child_policy") 
    print("Successfully loaded trained model.")
except Exception as e:
    print(f"Warning: Could not load trained model ({e}). Using untested policy.")

# --- CHANGE 3: Register YOUR environment ---
register(
    id="Child_Env",
    entry_point="app.simulation.envs.ChildEnv:ChildEnv", 
)
env_id = "Child_Env" 


def check_solution(instance, solution_path):
    # ... (NO CHANGES TO THIS FUNCTION AS REQUESTED) ...
    is_valid, error = True, None
    df = pd.read_csv(solution_path, sep=";")
    eps = 1e-4

    # Check if the customer is served after arrival
    if (df["start"] < df["arrival"]).any():
            invalid_start = df[df["start"] < df["arrival"]]
            return False, f"Some rows have start before arrival:\n{invalid_start}"

    # Check if customer served more than once
    if df["client"].duplicated().any():
        duplicates = df[df.duplicated(subset="client", keep=False)]
        return False, f"Some clients appear more than once:\n{duplicates}"
    
    # Check the end is start + real_proc_time
    if ((df["start"] + df["real_proc_time"] - df["end"]).abs() > eps).any():
        invalid_end = df[
            (df["start"] + df["real_proc_time"] - df["end"]).abs() > eps
        ]
        return False, f"Some service have incoherent end:\n{invalid_end}"
        
    # Server and customer creation from insatnce
    customers = Env._create_customers_from_steps(instance.timeline)
    servers = Env._build_servers_from_average_matrix(instance.average_matrix)
    customer_ids = set(customers.keys())
    server_ids = set(servers.keys())

    # Invalid customer id
    if not set(df["client"]).issubset(customer_ids):
        bad = set(df["client"]) - customer_ids
        return False, f"Invalid client ids: {bad}"

    # Invalid server id
    if not set(df["server"]).issubset(server_ids):
        bad = set(df["server"]) - server_ids
        return False, f"Invalid server ids: {bad}"
    
    df = df.copy()

    # Check arrival time
    df["expected_arrival"] = df["client"].map(
        {cid: c.arrival_time for cid, c in customers.items()}
    )

    if not (df["arrival"] == df["expected_arrival"]).all():
        bad = df[df["arrival"] != df["expected_arrival"]]
        return False, f"Invalid arrival time:\n{bad}"

    # Check real service duration
    df["expected_service"] = df.apply(
        lambda r: customers[r.client].real_service_times[r.server],
        axis=1
    )

    if ((df["expected_service"] - df["real_proc_time"]).abs() > eps).any():
        bad = df[
            (df["expected_service"] - df["real_proc_time"]).abs() > eps
        ]
        return False, f"Invalid service duration:\n{bad}"
        
    # Check servers serves only one customer at once
    df = df.sort_values(["server", "start"])
    # Logic to check overlap for a specific server
    # Shift end time down to compare with next start time
    df['prev_end'] = df.groupby('server')['end'].shift()
    overlap = df[(df['prev_end'] > df['start'] + eps)]

    if not overlap.empty:
        return False, f"Server overlap detected:\n{overlap[['server', 'start', 'end', 'prev_end']]}"
    return True, None
 
for instance_id in instance_set: 
    instance = Instance.create(Instance.SourceType.FILE,
                f"{root_path}/timeline_{instance_id}.json",
                f"{root_path}/average_matrix_{instance_id}.json",
                f"{root_path}/appointments_{instance_id}.json",
                f"{root_path}/unavailability_{instance_id}.json")
    for run in range(NB_RUNS_INST):     
        print(f"\n\nEvaluation of instance {instance_id} and run {run}")   
        # --- CHANGE 4: Create ChildEnv instead of RandomEnv ---
        env = gym.make(env_id, mode=Env.MODE.TEST, instance=instance)
        
        sol_path = f"./results/tmp/result_tmp_{instance_id}_{run}.csv"
        
        # Run the simulation using your trained model
        # Note: 'save_to_csv' logic must exist in your ChildPolicy.simulate or Policy.simulate method
        model.simulate(env, print_logs=False, save_to_csv=True, path="./results/tmp/", file_name=f"result_tmp_{instance_id}_{run}.csv")
        
        policy_evaluation = PolicyEvaluation(instance.timeline, instance.appointments, clients_history=model.customers_history)
        policy_evaluation.evaluate()
        
        # Check validity
        is_valid_sol, error = check_solution(instance, sol_path)
        
        if not is_valid_sol:
            score = -1
            is_valid = False
            print(f"Error in instance {instance_id}, {error}")
            break # Break run loop

        score += policy_evaluation.final_grade
    
    if not is_valid:
        break # Break instance loop
 
if is_valid:    
    score /= len(instance_set) * NB_RUNS_INST
 
print(f"\nFinal score: {score}")