# NIDS Adversarial Evaluation Pipeline

This project evaluates the robustness of academic Network Intrusion Detection Systems (NIDS) against synthetic adversarial attacks using a modular, reproducible Python pipeline.

## **1. Installation**

Make sure you have Python 3.8+ and pip installed.

### **Quick Setup**
```sh
# Install all dependencies
pip install -r gan_requirement.txt

# Check if everything is ready
python check_dependencies.py
```

### **Manual Installation**
If you prefer to install packages individually:
```sh
pip install numpy pandas scikit-learn tensorflow matplotlib joblib seaborn requests
pip install shap lime  # Optional: for explainability features
```

> **Note:** SHAP and LIME are optional dependencies for explainability. The pipeline will work without them but will skip SHAP/LIME explanations.

---

## **2. Pipeline Overview**

The pipeline consists of the following scripts:

- **generator.py**: Trains a GAN on NSL-KDD and generates synthetic benign, adversarial, and mimic packets.
- **DLNID.py**: Trains and evaluates a deep learning NIDS (CNN+LSTM+Attention).
- **LsSVM_Fast.py**: Trains and evaluates a fast Least Squares SVM with optimized feature selection (recommended).
- **LsSVM.py**: Original LS-SVM implementation with exhaustive feature selection (slower but more thorough).
- **compare_nids.py**: Compares the metrics of both NIDS models.
- **evaluator.py**: Evaluates both NIDS on GAN-generated packets and provides explainability (SHAP/LIME).
- **check_dependencies.py**: Validates that all required packages are installed.

All outputs are saved in versioned subfolders for easy tracking and reproducibility.

---

## **3. How to Run the Full Pipeline**

### **Automated Pipeline (Recommended)**
```sh
# Make script executable (Linux/Mac)
chmod +x run_nids_pipeline.sh

# Run the complete pipeline
./run_nids_pipeline.sh
```

The script will:
- ✅ Check dependencies
- ✅ Install/update packages
- ✅ Generate synthetic packets
- ✅ Train and evaluate both models
- ✅ Compare models
- ✅ Run adversarial evaluation
- ✅ Provide progress updates and error handling

### **Step-by-step Manual Execution**

| Step | Command | Output |
|------|---------|--------|
| 1 | `pip install -r gan_requirement.txt` | All dependencies installed |
| 2 | `python check_dependencies.py` | Dependency validation |
| 3 | `python generator.py` | Synthetic packets in `generated_packets/` |
| 4 | `python DLNID.py` | DLNID model/results in `dlnid_results_*/` |
| 5 | `python LsSVM_Fast.py` | Fast LS-SVM model/results in `lssvm_fast_results/` |
| 6 | `python compare_nids.py` | Comparison plots/tables in `comparison_results/` |
| 7 | `python evaluator.py` | Evaluation/SHAP/LIME in `evaluator_results/` |

### **Custom Options**

You can run the generator with custom options, e.g.:
```sh
python generator.py --epochs 500 --batch_size 32 --n 200 --output_dir my_packets --types benign adversarial --force_retrain --version_tag test1
```

See the top of `gan_requirement.txt` for more examples.

---

## **4. Recent Fixes and Improvements**

### **Critical Bug Fixes**
- ✅ **Fixed missing dependencies**: Added `shap`, `lime`, `seaborn`, `requests` to requirements
- ✅ **Fixed encoder compatibility**: Generator now saves encoders in format expected by evaluator
- ✅ **Fixed model naming**: Consistent naming conventions across all scripts
- ✅ **Added error handling**: Graceful handling of missing optional dependencies
- ✅ **Improved data validation**: Better bounds checking for categorical features

### **Enhanced Features**
- ✅ **Dependency checker**: New `check_dependencies.py` script validates installation
- ✅ **Better error messages**: Clear feedback when things go wrong
- ✅ **Improved logging**: More informative progress updates
- ✅ **Robust file handling**: Better handling of missing files and directories
- ✅ **Enhanced visualizations**: More comprehensive performance plots

### **Code Quality Improvements**
- ✅ **Consistent error handling**: Try-catch blocks throughout the pipeline
- ✅ **Better documentation**: Improved docstrings and comments
- ✅ **Code organization**: Cleaner structure and separation of concerns
- ✅ **Type safety**: Better handling of data types and conversions

---

## **5. Output Organization**
- **Generated packets:** `generated_packets/gan_benign_<tag>.csv`, etc.
- **DLNID results:** `dlnid_results_<timestamp>/`
- **Fast LS-SVM results:** `lssvm_fast_results/`
- **Original LS-SVM results:** `lssvm_results/` (if using original version)
- **Comparison:** `comparison_results/comparison_<timestamp>/`
- **Evaluation:** `evaluator_results/eval_<timestamp>/`

All outputs are versioned and organized for easy comparison and reproducibility.

---

## **6. Troubleshooting**

### **Common Issues**

- **Missing files:** Ensure you have run all previous steps and that the required files exist. The scripts will always use the latest available files.
- **Dependency errors:** Run `python check_dependencies.py` to identify missing packages.
- **Model/encoder mismatch:** If you retrain models or generate new packets, always re-run the pipeline from the generator step.
- **SHAP/LIME errors:** These libraries can be slow or memory-intensive. Try reducing the number of samples explained if you encounter issues.

### **Error Recovery**

If a step fails:
1. Check the error message in the logs
2. Install any missing dependencies: `pip install <package_name>`
3. Re-run the failed step: `python <script_name>.py`
4. If problems persist, restart from the beginning: `./run_nids_pipeline.sh`

### **Performance Tips**

- **Memory issues:** Reduce batch sizes in generator.py and DLNID.py
- **Slow training:** Use GPU acceleration if available (TensorFlow will auto-detect)
- **Large datasets:** Consider using smaller subsets for testing

---

## **7. Extending the Pipeline**
- You can add new NIDS models by following the modular structure.
- To automate the entire pipeline, you can write a shell script or Python orchestrator that runs all steps in sequence.
- The encoder structure is now standardized for easy integration of new models.

---

## **8. Contact**
For questions or issues, please contact the project maintainer.

---

## **9. Changelog**

### **Latest Version (Fixed)**
- Fixed all critical dependency and compatibility issues
- Added comprehensive error handling and validation
- Improved user experience with better feedback and documentation
- Enhanced code quality and maintainability 