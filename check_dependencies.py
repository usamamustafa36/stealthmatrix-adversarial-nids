#!/usr/bin/env python3
"""
Dependency checker for NIDS Adversarial Evaluation Pipeline
Checks if all required packages are installed and provides helpful error messages.
"""

import sys
import importlib
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s:%(message)s')

# Required packages with their import names and pip names
REQUIRED_PACKAGES = {
    'numpy': 'numpy',
    'pandas': 'pandas', 
    'sklearn': 'scikit-learn',
    'tensorflow': 'tensorflow',
    'matplotlib': 'matplotlib',
    'joblib': 'joblib',
    'seaborn': 'seaborn',
    'requests': 'requests'
}

# Optional packages (for GPU acceleration and explainability)
OPTIONAL_PACKAGES = {
    'shap': 'shap',
    'lime': 'lime'
}

# GPU packages (may have CUDA conflicts)
GPU_PACKAGES = {
    'thundersvm': 'thundersvm'
}

def check_package(package_name, pip_name):
    """Check if a package is installed."""
    try:
        importlib.import_module(package_name)
        return True
    except ImportError:
        return False

def main():
    """Check all dependencies and report status."""
    print("🔍 Checking NIDS Pipeline Dependencies...")
    print("=" * 50)
    
    # Check required packages
    print("\n📦 Required Packages:")
    missing_required = []
    
    for package_name, pip_name in REQUIRED_PACKAGES.items():
        if check_package(package_name, pip_name):
            print(f"✅ {package_name}")
        else:
            print(f"❌ {package_name} (install with: pip install {pip_name})")
            missing_required.append(pip_name)
    
    # Check optional packages
    print("\n🔧 Optional Packages (for explainability):")
    missing_optional = []
    
    for package_name, pip_name in OPTIONAL_PACKAGES.items():
        if check_package(package_name, pip_name):
            print(f"✅ {package_name}")
        else:
            print(f"⚠️  {package_name} (install with: pip install {pip_name})")
            missing_optional.append(pip_name)
    
    # Check GPU packages (may have CUDA conflicts)
    print("\n🚀 GPU Packages (may have CUDA conflicts):")
    gpu_issues = []
    
    for package_name, pip_name in GPU_PACKAGES.items():
        try:
            if check_package(package_name, pip_name):
                print(f"✅ {package_name}")
            else:
                print(f"⚠️  {package_name} (install with: pip install {pip_name})")
                gpu_issues.append(pip_name)
        except Exception as e:
            print(f"❌ {package_name} (CUDA/library conflict: {str(e)[:50]}...)")
            gpu_issues.append(pip_name)
    
    # Summary
    print("\n" + "=" * 50)
    
    if missing_required:
        print(f"❌ Missing {len(missing_required)} required package(s):")
        print(f"   pip install {' '.join(missing_required)}")
        print("\n⚠️  The pipeline will fail without these packages!")
        return False
    else:
        print("✅ All required packages are installed!")
    
    if missing_optional:
        print(f"⚠️  Missing {len(missing_optional)} optional package(s):")
        print(f"   pip install {' '.join(missing_optional)}")
        print("   (SHAP/LIME explanations will be skipped)")
    else:
        print("✅ All optional packages are installed!")
    
    if gpu_issues:
        print(f"⚠️  GPU package issues detected:")
        print("   (GPU acceleration will be skipped, using CPU versions)")
        print("   This is normal and won't affect pipeline execution")
    
    print("\n🚀 Ready to run the NIDS pipeline!")
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1) 