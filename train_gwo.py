#!/usr/bin/env python3
"""
Training script with fixed GWO implementation
"""

from config import Config
from train import main

print("\n" + "="*70)
print("FACIAL RECOGNITION TRAINING WITH FIXED GWO")
print("="*70)
    
config = Config()
    
    # Verify GWO settings
print("\nGWO Configuration:")
print(f"  - Enabled: {config.USE_GWO}")
print(f"  - Population Size: {config.GWO_POPULATION_SIZE}")
print(f"  - Max Iterations: {config.GWO_MAX_ITERATIONS}")
print(f"  - Epochs per evaluation: {config.GWO_EPOCHS_PER_EVAL}")
print(f"  - Learning Rate range: [{config.LR_MIN:.2e}, {config.LR_MAX:.2e}]")
print(f"  - Weight Decay range: [{config.WD_MIN:.2e}, {config.WD_MAX:.2e}]")
    
total_evals = config.GWO_POPULATION_SIZE * config.GWO_MAX_ITERATIONS
gwo_time = total_evals * config.GWO_EPOCHS_PER_EVAL * 3 / 60  # minutes
final_time = config.NUM_EPOCHS * 3 / 60
total_time = (gwo_time + final_time) / 60  # hours
    
print(f"\nEstimated Time:")
print(f"  - GWO Search: ~{gwo_time:.0f} minutes ({total_evals} evaluations)")
print(f"  - Final Training: ~{final_time:.0f} minutes")
print(f"  - Total: ~{total_time:.1f} hours")
    
proceed = input("\nProceed with training? (yes/no): ").strip().lower()
if proceed in ['yes', 'y']:
    main()
else:
    print("\n[INFO] Training cancelled.")