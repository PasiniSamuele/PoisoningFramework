# ANP Detection-Only Adaptation

## Overview
This document describes the adaptation of the Adversarial Neuron Pruning (ANP) defense method to function as a **detection-only** tool, similar to the Neural Cleanse (NC) adaptation.

## Key Changes

### 1. **Purpose Shift**
- **Before**: ANP was designed to both detect and mitigate backdoors by training masks and then pruning suspected neurons
- **After**: ANP now only detects backdoors by analyzing the distribution of learned mask values, without performing any pruning

### 2. **Data Requirements**
- **Before**: Required both clean training data AND backdoor test data
- **After**: Requires **ONLY clean data** (clean_train and clean_test)
- No backdoor data is needed for detection

### 3. **Detection Methodology**

#### How it Works:
1. **Train Neuron Masks** using clean data only
   - ANP trains masks that indicate neuron importance for adversarial robustness
   - Clean neurons maintain high mask values
   - Backdoor neurons tend to have low mask values (they're "adversarially fragile")

2. **Analyze Mask Distribution**
   - Collect all mask values across the network
   - Compute statistics: median, MAD (Median Absolute Deviation), min, max, mean, std

3. **Outlier Detection**
   - Uses MAD-based outlier detection (same approach as NC)
   - Formula: `min_mad = |min(mask_values) - median(mask_values)| / MAD`
   - Threshold: `min_mad >= 2.0` indicates backdoor presence
   - Rationale: An anomalous cluster of low mask values suggests backdoor neurons

4. **Return Detection Result**
   - No model modification or pruning
   - Returns JSON with detection verdict and statistics

### 4. **Code Changes**

#### Removed Components:
- `evaluate_by_number()` - pruning evaluation function
- `evaluate_by_threshold()` - threshold-based pruning function  
- `pruning()` - function that zeros out neuron weights
- All pruning-related arguments:
  - `acc_ratio`
  - `pruning_by`
  - `pruning_max`
  - `pruning_step`
  - `pruning_number`

#### Added Components:
- `detect_backdoor_from_masks()` - New function for outlier detection on mask values
- Detection parameters:
  - `detection_method` (default: 'mad')
  - `mad_threshold` (default: 2.0)
- JSON output format for detection results

#### Modified Components:
- `mitigation()` method:
  - Removed backdoor test data loading
  - Removed pruning evaluation loops
  - Added mask analysis and outlier detection
  - Returns detection result dict instead of pruned model
  
- Class docstring updated to reflect detection-only purpose
- Training loop simplified (no poison test metrics)

### 5. **Output Format**

The detection result is saved as `detection_result.json`:

```json
{
    "is_backdoor": true/false,
    "dataset": "cifar10",
    "model": "resnet18",
    "num_neurons_analyzed": 12345,
    "detection_statistics": {
        "median": 0.8234,
        "mad": 0.1245,
        "min_mad": 2.56,
        "mean": 0.7891,
        "std": 0.2134,
        "min": 0.0123,
        "max": 0.9987,
        "threshold_used": 2.0,
        "num_low_masks": 234,
        "total_neurons": 12345,
        "low_mask_ratio": 0.019,
        "detection_method": "MAD"
    },
    "timestamp": "2025-11-26 10:30:45"
}
```

### 6. **Usage Example**

```python
import argparse
from defense.anp import anp

parser = argparse.ArgumentParser(description='ANP Detection')
anp.add_arguments(parser)
args = parser.parse_args()

# Initialize detector
anp_detector = anp(args)

# Run detection (only needs clean data in result_file)
args.result_file = 'model_to_analyze'
detection_result = anp_detector.defense(args.result_file)

# Check result
if detection_result['is_backdoor']:
    print("⚠️  Backdoor detected!")
else:
    print("✅ Model appears clean")
```

### 7. **Advantages of Detection-Only Approach**

1. **No Backdoor Data Required**: Can analyze models without knowing the attack type or having poisoned samples
2. **Faster Execution**: No pruning evaluation loop (much faster than original ANP)
3. **Non-Destructive**: Model is not modified, only analyzed
4. **Standardized Output**: JSON format consistent with other detection tools (like NC)
5. **Clear Detection Signal**: Binary yes/no verdict with supporting statistics

### 8. **Theoretical Justification**

**Why does this work?**

- ANP's adversarial training forces each neuron to be robust to perturbations
- Clean neurons learn to resist adversarial noise → high mask values
- Backdoor neurons are "fragile" - they rely on specific trigger patterns → low mask values when faced with adversarial perturbations
- The distribution of mask values reveals this dichotomy
- An anomalous cluster of low masks indicates the presence of backdoor neurons

This is analogous to NC, where:
- NC reverse-engineers minimal triggers for each class
- Backdoor classes have anomalously small trigger norms
- ANP analyzes neuron robustness instead of trigger size
- Both use MAD-based outlier detection on their respective metrics

### 9. **Comparison with NC**

| Aspect | Neural Cleanse (NC) | ANP Detection |
|--------|-------------------|---------------|
| Detection Signal | Trigger norm (L1/L2) | Neuron mask values |
| Requires | Clean data only | Clean data only |
| Method | Reverse engineer triggers | Train adversarial masks |
| Outlier Detection | MAD on trigger norms | MAD on mask values |
| Output | detection_result.json | detection_result.json |
| Mitigation | Removed | Removed |

## Configuration

Key parameters in `config/defense/anp/config.yaml`:

```yaml
# Training parameters (for mask learning)
anp_eps: 0.4          # Perturbation budget
anp_steps: 10         # Adversarial steps
anp_alpha: 0.2        # Balance between clean and robust loss
nb_iter: 1000         # Mask training iterations
print_every: 100      # Logging frequency

# Detection parameters
detection_method: 'mad'    # Outlier detection method
mad_threshold: 2.0         # MAD threshold for backdoor detection
```

## Future Enhancements

Potential improvements:
1. **Per-layer analysis**: Detect which layers contain backdoor neurons
2. **Multiple detection methods**: Add percentile-based or statistical tests
3. **Confidence scores**: Provide probabilistic backdoor likelihood
4. **Visualization**: Plot mask value distributions with anomaly highlighting
5. **Adaptive thresholds**: Learn optimal MAD threshold from known clean models

## Conclusion

The ANP detection adaptation successfully transforms a mitigation tool into a clean-data-only detector, following the same philosophy as the NC adaptation. This provides defenders with another tool for analyzing potentially backdoored models without requiring access to backdoor data or modifying the model.
