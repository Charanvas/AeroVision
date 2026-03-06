import numpy as np
import torch
import copy
from tqdm import tqdm

class GreyWolfOptimizer:
    """Grey Wolf Optimizer for hyperparameter tuning"""
    
    def __init__(self, objective_function, bounds, population_size=3, max_iterations=2, verbose=True):
        """
        Initialize GWO
        
        Args:
            objective_function: Function to minimize (returns validation loss)
            bounds: List of tuples [(min, max), ...] for each parameter
            population_size: Number of wolves in population
            max_iterations: Maximum iterations
        """
        self.objective_function = objective_function
        self.bounds = np.array(bounds)
        self.population_size = population_size
        self.max_iterations = max_iterations
        self.dim = len(bounds)
        self.verbose = verbose
        
        # Initialize population in log space for better exploration
        self.positions = np.zeros((self.population_size, self.dim))
        for i in range(self.dim):
            # Use log space for learning rate and weight decay
            log_min = np.log10(self.bounds[i, 0])
            log_max = np.log10(self.bounds[i, 1])
            self.positions[:, i] = 10 ** np.random.uniform(log_min, log_max, self.population_size)
        
        # Initialize alpha, beta, delta wolves
        self.alpha_pos = np.zeros(self.dim)
        self.alpha_score = float('inf')
        
        self.beta_pos = np.zeros(self.dim)
        self.beta_score = float('inf')
        
        self.delta_pos = np.zeros(self.dim)
        self.delta_score = float('inf')
        
        self.convergence_curve = []
        self.history = []
        
    def optimize(self):
        """Run GWO optimization"""
        if self.verbose:
            print("\n" + "="*70)
            print("Grey Wolf Optimizer - Hyperparameter Tuning")
            print("="*70)
            print(f"Population Size: {self.population_size}")
            print(f"Max Iterations: {self.max_iterations}")
            print(f"Search Space Dimensions: {self.dim}")
            print(f"Bounds: {self.bounds.tolist()}")
            print("="*70)
        
        for iteration in range(self.max_iterations):
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"GWO Iteration {iteration + 1}/{self.max_iterations}")
                print(f"{'='*70}")
            
            # Evaluate all wolves
            for i in range(self.population_size):
                # Clip positions to bounds
                for j in range(self.dim):
                    self.positions[i, j] = np.clip(
                        self.positions[i, j],
                        self.bounds[j, 0],
                        self.bounds[j, 1]
                    )
                
                if self.verbose:
                    print(f"\nWolf {i+1}/{self.population_size}")
                    print(f"Parameters: {self.positions[i]}")
                
                # Calculate fitness
                try:
                    fitness = self.objective_function(self.positions[i])
                    
                    if self.verbose:
                        print(f"Validation Loss: {fitness:.6f}")
                    
                    # Store history
                    self.history.append({
                        'iteration': iteration,
                        'wolf': i,
                        'params': self.positions[i].copy(),
                        'fitness': fitness
                    })
                    
                except Exception as e:
                    print(f"[ERROR] Evaluation failed for wolf {i+1}: {e}")
                    fitness = float('inf')
                
                # Update alpha, beta, delta
                if fitness < self.alpha_score:
                    self.delta_score = self.beta_score
                    self.delta_pos = copy.deepcopy(self.beta_pos)
                    
                    self.beta_score = self.alpha_score
                    self.beta_pos = copy.deepcopy(self.alpha_pos)
                    
                    self.alpha_score = fitness
                    self.alpha_pos = copy.deepcopy(self.positions[i])
                    
                    if self.verbose:
                        print(f">>> New ALPHA wolf! Loss: {self.alpha_score:.6f}")
                
                elif fitness < self.beta_score:
                    self.delta_score = self.beta_score
                    self.delta_pos = copy.deepcopy(self.beta_pos)
                    
                    self.beta_score = fitness
                    self.beta_pos = copy.deepcopy(self.positions[i])
                    
                    if self.verbose:
                        print(f">>> New BETA wolf! Loss: {self.beta_score:.6f}")
                
                elif fitness < self.delta_score:
                    self.delta_score = fitness
                    self.delta_pos = copy.deepcopy(self.positions[i])
                    
                    if self.verbose:
                        print(f">>> New DELTA wolf! Loss: {self.delta_score:.6f}")
            
            # Display current best
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"Iteration {iteration + 1} Summary:")
                print(f"  Alpha (Best): {self.alpha_score:.6f} | Params: {self.alpha_pos}")
                print(f"  Beta (2nd):   {self.beta_score:.6f} | Params: {self.beta_pos}")
                print(f"  Delta (3rd):  {self.delta_score:.6f} | Params: {self.delta_pos}")
                print(f"{'='*70}")
            
            self.convergence_curve.append(self.alpha_score)
            
            # Early stopping if no improvement
            if len(self.convergence_curve) > 1:
                improvement = self.convergence_curve[-2] - self.convergence_curve[-1]
                if improvement < 0.001:  # Less than 0.1% improvement
                    if self.verbose:
                        print("\n[INFO] Early stopping: No significant improvement")
                    break
            
            # Update positions for next iteration (skip last iteration)
            if iteration < self.max_iterations - 1:
                # Calculate a (linearly decreasing from 2 to 0)
                a = 2 - (iteration + 1) * (2.0 / self.max_iterations)
                
                if self.verbose:
                    print(f"\n[INFO] Updating wolf positions (a={a:.3f})...")
                
                # Update positions
                for i in range(self.population_size):
                    for j in range(self.dim):
                        r1 = np.random.random()
                        r2 = np.random.random()
                        A1 = 2 * a * r1 - a
                        C1 = 2 * r2
                        D_alpha = abs(C1 * self.alpha_pos[j] - self.positions[i, j])
                        X1 = self.alpha_pos[j] - A1 * D_alpha
                        
                        r1 = np.random.random()
                        r2 = np.random.random()
                        A2 = 2 * a * r1 - a
                        C2 = 2 * r2
                        D_beta = abs(C2 * self.beta_pos[j] - self.positions[i, j])
                        X2 = self.beta_pos[j] - A2 * D_beta
                        
                        r1 = np.random.random()
                        r2 = np.random.random()
                        A3 = 2 * a * r1 - a
                        C3 = 2 * r2
                        D_delta = abs(C3 * self.delta_pos[j] - self.positions[i, j])
                        X3 = self.delta_pos[j] - A3 * D_delta
                        
                        self.positions[i, j] = (X1 + X2 + X3) / 3
        
        if self.verbose:
            print("\n" + "="*70)
            print("GWO Optimization Complete!")
            print("="*70)
            print(f"Best Validation Loss: {self.alpha_score:.6f}")
            print(f"Best Parameters: {self.alpha_pos}")
            print("="*70 + "\n")
        
        return self.alpha_pos, self.alpha_score, self.convergence_curve

def params_to_dict(params, config):
    """Convert parameter array to dictionary"""
    param_dict = {}
    
    if 'learning_rate' in config.GWO_PARAMS:
        idx = config.GWO_PARAMS.index('learning_rate')
        param_dict['learning_rate'] = float(params[idx])
    
    if 'weight_decay' in config.GWO_PARAMS:
        idx = config.GWO_PARAMS.index('weight_decay')
        param_dict['weight_decay'] = float(params[idx])
    
    return param_dict