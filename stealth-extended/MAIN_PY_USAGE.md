# Main.py - Complete NIDS Pipeline Runner

## Overview
`main.py` is a comprehensive single-script solution that runs the complete Network Intrusion Detection System (NIDS) adversarial evaluation pipeline.

## Features
- **Single Command Execution**: Run the entire pipeline with one command
- **Automatic Phase Management**: Handles all 6 phases sequentially
- **Organized Output**: Creates clean, organized results in `pipeline_results/`
- **Error Handling**: Robust error handling with graceful degradation
- **Progress Tracking**: Real-time progress updates and logging
- **Result Validation**: Validates outputs and handles partial failures

## Usage

### Basic Usage
```bash
python3 main.py
```

### Alternative Execution
```bash
./main.py
```

## Pipeline Phases

The script automatically executes these phases in sequence:

1. **Environment Setup & Dependencies Check** (`check_dependencies.py`)
   - Validates all required packages
   - Checks GPU/CUDA availability
   - Critical phase

2. **Synthetic Packet Generation (GAN)** (`generator.py`)
   - Trains GAN on NSL-KDD dataset
   - Generates synthetic network packets
   - Creates adversarial and mimic attacks
   - Critical phase

3. **Deep Learning NIDS Training (DLNID)** (`DLNID.py`)
   - Trains CNN+LSTM+Attention model
   - Generates performance visualizations
   - Critical phase

4. **Traditional ML NIDS Training (LS-SVM Fast)** (`LsSVM_Fast.py`)
   - Trains fast LS-SVM model
   - Performs feature selection
   - Critical phase

5. **Model Comparison & Analysis** (`compare_nids.py`)
   - Compares DLNID vs LS-SVM performance
   - Generates comparison charts
   - Optional phase

6. **Adversarial Evaluation** (`evaluator.py`)
   - Tests models on GAN-generated attacks
   - Generates LIME explanations
   - Optional phase

## Output Structure

```
pipeline_results/
├── phase_01_dependencies/     (Dependency check results)
├── phase_02_gan_packets/      (GAN model + synthetic packets + loss plot)
├── phase_03_dlnid_model/      (DLNID model + 8 performance visualizations)
├── phase_04_lssvm_model/      (LS-SVM model + 3 performance visualizations)
├── phase_05_comparison/       (2 comparison charts + analysis table)
└── phase_06_evaluation/       (LIME explanations + evaluation summary)
```

## Logging

- **Console Output**: Real-time progress updates
- **Log File**: `main_pipeline.log` - Detailed execution log
- **JSON Results**: `pipeline_results_YYYYMMDD_HHMMSS.json` - Structured results

## Error Handling

The script handles various error scenarios:

- **GPU/CUDA Issues**: Continues with CPU-only execution
- **Plotting Failures**: Copies main results despite visualization issues
- **Script Timeouts**: 1-hour timeout per phase
- **Missing Dependencies**: Graceful degradation for optional packages

## Expected Runtime

- **Total Time**: ~20-30 minutes
- **Phase 1**: ~3 seconds (Dependencies)
- **Phase 2**: ~1 minute (GAN training)
- **Phase 3**: ~10 minutes (DLNID training)
- **Phase 4**: ~8 minutes (LS-SVM training)
- **Phase 5**: ~1 minute (Comparison)
- **Phase 6**: ~1 minute (Evaluation)

## Success Criteria

The pipeline is considered successful if:
- All critical phases (1-4) complete successfully
- Optional phases (5-6) complete or fail gracefully
- Results are properly organized in `pipeline_results/`

## Troubleshooting

### Common Issues

1. **Qt/OpenCV Errors**: Fixed automatically with matplotlib backend
2. **CUDA Conflicts**: Handled gracefully, continues with CPU
3. **Memory Issues**: Script includes timeout protection
4. **Permission Errors**: Ensure write permissions in project directory

### Log Analysis

Check `main_pipeline.log` for detailed error information:
```bash
tail -f main_pipeline.log
```

### Manual Phase Execution

If needed, individual phases can be run manually:
```bash
python3 check_dependencies.py
python3 generator.py
python3 DLNID.py
python3 LsSVM_Fast.py
python3 compare_nids.py
python3 evaluator.py
```

## Dependencies

The script requires all dependencies listed in `gan_requirement.txt`:
- TensorFlow/Keras
- Scikit-learn
- Pandas/NumPy
- Matplotlib/Seaborn
- Joblib
- Optional: SHAP, LIME, ThunderSVM

## Output Files

### Generated Files
- **Models**: Trained DLNID and LS-SVM models
- **Data**: GAN-generated synthetic packets
- **Visualizations**: 15+ performance and comparison charts
- **Metrics**: CSV files with detailed performance metrics
- **Explanations**: LIME model interpretability plots

### Log Files
- `main_pipeline.log`: Complete execution log
- `pipeline_results_*.json`: Structured results data

## Example Output

```
🎉 NIDS Pipeline completed successfully!
📁 Check the organized results in pipeline_results/:
   - phase_01_dependencies/     (Dependency check results)
   - phase_02_gan_packets/      (GAN-generated synthetic packets)
   - phase_03_dlnid_model/      (Deep learning NIDS model & results)
   - phase_04_lssvm_model/      (Traditional ML NIDS model & results)
   - phase_05_comparison/       (Model comparison charts & tables)
   - phase_06_evaluation/       (Adversarial evaluation & explanations)
```

## Support

For issues or questions:
1. Check the log file `main_pipeline.log`
2. Verify all dependencies are installed
3. Ensure sufficient disk space (5+ GB recommended)
4. Check system memory (8+ GB recommended)
