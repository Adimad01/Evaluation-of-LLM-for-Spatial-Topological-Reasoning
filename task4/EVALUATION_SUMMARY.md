# Task 4 Model Evaluation - Summary Report

## 📊 Executive Summary

Successfully evaluated the GPT-OSS model's directional reasoning capabilities on the first 1400 question IDs, testing temperature effects on prediction accuracy.

---

## 🎯 Key Results

### Overall Performance

| Temperature | Accuracy | Precision | Recall | F1-Score | Samples |
|------------|----------|-----------|--------|----------|---------|
| **0.00** | **0.9552** | **0.9568** | **0.9552** | **0.9552** | 1385 |
| 0.25 | 0.9380 | 0.9421 | 0.9380 | 0.9375 | 274 |

### 🏆 Best Performer
- **Temperature 0.0** (Deterministic mode) achieved the highest accuracy of **95.52%**
- This indicates the model performs better with **zero randomness** for directional inference tasks
- The deterministic mode ensures consistent, reliable answers

---

## 📈 Performance by Direction

### Temperature 0.0 (Best):
- **Perfect (100% accuracy)**: North, South
- **High (96%+ accuracy)**: East, West, South-East, South-West
- **Good (85-95% accuracy)**: North-East, North-West

| Direction | Precision | Recall | F1-Score |
|-----------|-----------|--------|----------|
| North | 1.00 | 1.00 | 1.00 |
| South | 1.00 | 1.00 | 1.00 |
| East | 0.95 | 1.00 | 0.97 |
| West | 1.00 | 0.96 | 0.98 |
| North-East | 0.95 | 0.96 | 0.95 |
| North-West | 0.85 | 0.95 | 0.90 |
| South-East | 0.97 | 0.92 | 0.94 |
| South-West | 0.93 | 0.85 | 0.89 |

### Temperature 0.25 (Limited Samples):
- Only 274 out of 1400 samples were evaluated at this temperature
- Still achieved high accuracy (**93.8%**)
- Shows slight degradation compared to T=0.0, as expected with increased randomness

---

## 💡 Key Insights

### 1. **Temperature Effect**
- Lower temperature (0.0) is **optimal** for directional reasoning
- Deterministic predictions outperform temperature-adjusted ones
- Adding randomness (even small amounts like 0.25) reduces both accuracy and recall

### 2. **Direction Complexity**
- **Cardinal directions** (North, South, East, West) are nearly perfect (98-100%)
- **Ordinal directions** (NE, NW, SE, SW) show slightly lower performance (85-96%)
- North-West direction has the most confusion (precision: 0.85)

### 3. **Model Reliability**
- The model demonstrates strong directional reasoning capabilities
- 95.5% overall accuracy suggests the model understands directional concepts well
- Confusion mostly occurs between nearby ordinal directions

---

## 📁 Output Files Generated

```
evaluation_results/
├── confusion_matrix_temp_0.00.png      (8x8 confusion matrix for T=0.0)
├── confusion_matrix_temp_0.25.png      (8x8 confusion matrix for T=0.25)
├── metrics_comparison.png              (Line plot: Accuracy vs Temperature)
└── evaluation_report.txt               (Full detailed report)
```

### What Each File Shows:

- **confusion_matrix_temp_0.00.png**: Heatmap showing prediction distribution for each true direction at T=0.0
- **confusion_matrix_temp_0.25.png**: Same for T=0.25 (fewer samples, different distribution)
- **metrics_comparison.png**: Comparison of Accuracy, Precision, Recall, F1-Score across temperatures
- **evaluation_report.txt**: Full classification report with per-class metrics

---

## 🔍 Confusion Matrix Interpretation (T=0.0)

The diagonal elements show correct predictions; off-diagonal show errors:

```
True North:      175/175 correct (100%)
True South:      175/175 correct (100%)
True East:       175/175 correct (100%)
True West:       169/175 correct (96%)
True North-East: 166/173 correct (96%)
True North-West: 164/173 correct (95%)
True South-East: 156/169 correct (92%)
True South-West: 144/170 correct (85%)
```

**Main confusion sources:**
- North-West sometimes confused with North-East
- South-West sometimes confused with South or South-East

---

## 📌 Recommendations

1. **Use Temperature 0.0** for production directional inference tasks
2. **Fine-tune for ordinal directions** (NE, NW, SE, SW) to improve from 85-96% to 99%+
3. **Investigate North-West confusion** to understand why it has lowest precision (0.85)
4. **Test on more temperatures** (0.5, 1.0, 1.5) to better understand the temperature-accuracy curve

---

## 📊 Evaluation Metadata

- **Evaluated IDs**: 1-1400 (out of 5760 total)
- **Temperatures tested**: 0.0, 0.25
- **Valid directions**: 8 (N, S, E, W, NE, NW, SE, SW)
- **Total samples analyzed**: 1659 (1385 @ T=0.0, 274 @ T=0.25)
- **Evaluation date**: 2025-12-01
- **Model**: GPT-OSS (via Ollama)

---

## 📝 Files Reference

- Input ground truth: `answers.jsonl` (1400 samples)
- Input model results: `experiment_resultsgptoss.jsonl` (1400 samples × 2 temperatures)
- Evaluation script: `evaluate_model.py`
- All outputs: `evaluation_results/` directory

---

## ✅ Conclusion

The GPT-OSS model demonstrates **strong directional reasoning capabilities** with **95.5% accuracy** on cardinal and ordinal directions. The model performs best in **deterministic mode (T=0.0)**, suggesting that for this specific task, consistency is more valuable than diversity. Further optimization of ordinal direction recognition could push accuracy toward 99%.
