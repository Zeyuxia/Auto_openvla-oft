
import torch

def test_unified_gather_logic():
    print("--- Test Start ---")
    B = 1
    # Mock Config
    start_layer = 10
    v_num = 10 # 5 Head + 5 Wrist
    tokens_per_view = 5
    text_len = 5
    seq_len = 1 + v_num + text_len # 1[BOS] + 10[Vis] + 5[Text] = 16
    
    # Mock Hidden States (just indices to verify gather)
    # [1, 16, 1]
    hidden_states = torch.arange(seq_len).float().view(B, seq_len, 1)
    
    # Mock Global Indices (0..15)
    global_indices = torch.arange(seq_len).view(B, seq_len)
    
    print(f"Original Hidden: {hidden_states.squeeze().tolist()}")
    print(f"Original Globals: {global_indices.squeeze().tolist()}")
    
    # Mock Pruning Decisions
    c_h = 5
    c_w = 5
    
    # Decisions: Keep Head indices [0, 2, 4] (Local 0-4), Keep Wrist indices [1, 3] (Local 0-4)
    # Note: These are local sort indices
    idx_h = torch.tensor([[0, 2, 4]]) # Keep 3
    idx_w = torch.tensor([[1, 3]])    # Keep 2
    
    k_h = 3
    k_w = 2

    # --- Logic under Test ---
    
    # 1. BOS [0]
    dev = hidden_states.device
    idx_bos = torch.zeros((B, 1), dtype=torch.long, device=dev)
    
    # 2. Head [1 + idx_h]
    idx_h_shifted = idx_h + 1
    
    # 3. Wrist [1 + c_h + idx_w]
    idx_w_shifted = idx_w + (1 + c_h)
    
    # 4. Text [1 + c_h + c_w ... End]
    text_start_idx = 1 + c_h + c_w
    idx_text = torch.arange(text_start_idx, seq_len, device=dev).unsqueeze(0).expand(B, -1)

    full_indices = torch.cat([idx_bos, idx_h_shifted, idx_w_shifted, idx_text], dim=1)
    
    print(f"Full Indices: {full_indices.squeeze().tolist()}")
    
    # Expected Indices:
    # 0 [BOS]
    # 1+0=1, 1+2=3, 1+4=5 [Head] -> Orig 1,3,5
    # 1+5+1=7, 1+5+3=9    [Wrist] -> Orig 7,9
    # 11, 12, 13, 14, 15  [Text]
    # Expected: [0, 1, 3, 5, 7, 9, 11, 12, 13, 14, 15]
    
    # Apply Gather
    expanded_indices = full_indices.unsqueeze(-1).expand(-1, -1, hidden_states.size(-1))
    pruned_hidden = hidden_states.gather(1, expanded_indices)
    
    result_list = pruned_hidden.squeeze().tolist()
    expected_list = [0.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    
    print(f"Pruned Result: {result_list}")
    
    assert result_list == expected_list, "Gather Logic Failed!"
    print("✅ Gather Logic Verified!")
    
    # Verify Global Indices Gather
    new_globals = global_indices.gather(1, full_indices)
    print(f"New Globals: {new_globals.squeeze().tolist()}")
    
    assert new_globals.squeeze().tolist() == [0, 1, 3, 5, 7, 9, 11, 12, 13, 14, 15]
    print("✅ Global Indices Tracking Verified!")

if __name__ == "__main__":
    test_unified_gather_logic()
