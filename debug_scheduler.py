
import math

def generate_schedule_aligned(target, x0, k, start_layer, num_layers, tokens_per_view):
    """ 
    Derived from autoprune_patch_improved.py
    """
    layers = range(start_layer, num_layers)
    num_pruning_layers = len(layers)
    
    # 1. Check
    if target >= tokens_per_view:
        return [1.0] * num_pruning_layers

    # Total Budget (The Area under the curve)
    target_total_budget = target * num_pruning_layers
    
    # 2. Raw Curve
    raw_curve = []
    for l in layers:
        val = 1.0 / (1.0 + math.exp(k * (l - x0)))
        raw_curve.append(val)
    
    # 3. Binary Search
    low = 0.0
    high = 100.0
    best_scale = 1.0
    min_diff = float('inf')
    
    print(f"DEBUG: Target Avg: {target} | Total Area Budget: {target_total_budget}")
    
    debug_trace = []

    for i in range(50):
        mid = (low + high) / 2
        
        current_sum_tokens = 0
        for r in raw_curve:
            # Scaled ratio for layer i
            scaled_r = min(1.0, r * mid)
            current_sum_tokens += (scaled_r * tokens_per_view)
        
        diff = abs(current_sum_tokens - target_total_budget)
        
        if i % 10 == 0:
            debug_trace.append(f"Iter {i}: mid={mid:.4f}, sum={current_sum_tokens:.1f}, diff={diff:.1f}")

        if diff < min_diff:
            min_diff = diff
            best_scale = mid
            if diff < 0.1:
                break
        
        if current_sum_tokens < target_total_budget:
            # Too few -> need more -> increase scale
            low = mid
        else:
            # Too many -> need less -> decrease scale
            high = mid
            
    print("\n".join(debug_trace))
    print(f"Best Scale: {best_scale}")
    
    # 4. Final Curve
    scaled_cumulative_ratios = [min(1.0, r * best_scale) for r in raw_curve]
    
    # 5. Step Ratios
    step_ratios = []
    prev = 1.0
    
    kept_tokens_history = []
    current_tokens = tokens_per_view
    
    for val in scaled_cumulative_ratios:
        if prev < 1e-9: 
            step = 1.0
        else:
            step = val / prev
        
        step = max(0.001, min(1.0, step))
        step_ratios.append(step)
        prev = val
        
        # Simulate execution
        current_tokens = int(current_tokens * step)
        kept_tokens_history.append(current_tokens)

    avg_tokens = sum(kept_tokens_history) / len(kept_tokens_history)
    final_tokens = kept_tokens_history[-1]
    
    print(f"Simulation Result:")
    print(f"  Start Tokens: {tokens_per_view}")
    print(f"  Final Tokens: {final_tokens}")
    print(f"  Avg Tokens: {avg_tokens:.2f} (Target: {target})")
    print(f"  History First 5: {kept_tokens_history[:5]}")
    print(f"  History Last 5: {kept_tokens_history[-5:]}")

# Run with User Scenarios
print("--- SCENARIO 1: Budget 70 ---")
generate_schedule_aligned(target=70, x0=8.0, k=0.4, start_layer=4, num_layers=32, tokens_per_view=256)

print("\n--- SCENARIO 2: Budget 127 (Half Total) ---")
generate_schedule_aligned(target=127, x0=8.0, k=0.4, start_layer=4, num_layers=32, tokens_per_view=256)
