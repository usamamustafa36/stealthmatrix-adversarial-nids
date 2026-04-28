#!/usr/bin/env python3
"""
NIDS Adversarial Evaluation Pipeline - Complete Main Script
==========================================================

This script runs the complete Network Intrusion Detection System (NIDS) 
adversarial evaluation pipeline in a single execution.

Pipeline Phases:
1. Environment Setup & Dependencies Check
2. Synthetic Packet Generation (GAN)
3. Deep Learning NIDS Training (DLNID)
4. Traditional ML NIDS Training (LS-SVM Fast)
5. Model Comparison & Analysis
6. Adversarial Evaluation

Author: NIDS Pipeline Team
Version: 1.0
"""

import os
import sys
import subprocess
import logging
import datetime
import shutil
from pathlib import Path
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s]: %(message)s',
    handlers=[
        logging.FileHandler('main_pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

class NIDSPipeline:
    """Complete NIDS Pipeline Runner"""
    
    def __init__(self):
        self.project_root = Path.cwd()
        self.results_root = self.project_root / "pipeline_results"
        self.start_time = datetime.datetime.now()
        self.results = {}
        
        # Phase configurations
        self.phases = {
            1: {
                'name': 'Environment Setup & Dependencies Check',
                'script': 'check_dependencies.py',
                'description': 'Validating all required packages and environment setup',
                'critical': True,
                'output_dir': 'phase_01_dependencies'
            },
            2: {
                'name': 'Synthetic Packet Generation (GAN)',
                'script': 'generator.py',
                'description': 'Training GAN and generating synthetic network packets',
                'critical': True,
                'output_dir': 'phase_02_gan_packets'
            },
            3: {
                'name': 'Deep Learning NIDS Training (DLNID)',
                'script': 'DLNID.py',
                'description': 'Training CNN+LSTM+Attention based deep learning NIDS',
                'critical': True,
                'output_dir': 'phase_03_dlnid_model'
            },
            4: {
                'name': 'Traditional ML NIDS Training (LS-SVM Fast)',
                'script': 'LsSVM_Fast.py',
                'description': 'Training fast LS-SVM based traditional ML NIDS',
                'critical': True,
                'output_dir': 'phase_04_lssvm_model'
            },
            5: {
                'name': 'Model Comparison & Analysis',
                'script': 'compare_nids.py',
                'description': 'Comparing DLNID and LS-SVM performance metrics',
                'critical': False,
                'output_dir': 'phase_05_comparison'
            },
            6: {
                'name': 'Adversarial Evaluation',
                'script': 'evaluator.py',
                'description': 'Evaluating models on GAN-generated adversarial packets',
                'critical': False,
                'output_dir': 'phase_06_evaluation'
            }
        }
        
        # Create results directory
        self.results_root.mkdir(exist_ok=True)
        
    def print_banner(self):
        """Print pipeline banner"""
        banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    NIDS ADVERSARIAL EVALUATION PIPELINE                     ║
║                           Complete Main Script v1.0                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Single-Script Execution of Network Intrusion Detection System Evaluation   ║
║  Using GAN-generated Adversarial Attacks for Robustness Testing            ║
╚══════════════════════════════════════════════════════════════════════════════╝
        """
        print(banner)
        logging.info("Starting NIDS Pipeline - Complete Main Script")
        
    def setup_phase_directory(self, phase_num):
        """Setup phase output directory with cleanup"""
        phase = self.phases[phase_num]
        output_dir = self.results_root / phase['output_dir']
        
        # Remove existing directory if it exists
        if output_dir.exists():
            shutil.rmtree(output_dir)
            logging.info(f"🗑️ Removed existing directory: {output_dir}")
        
        # Create new directory
        output_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"📁 Created phase directory: {output_dir}")
        return output_dir
        
    def execute_phase(self, phase_num):
        """Execute a single phase"""
        phase = self.phases[phase_num]
        
        print(f"\n{'='*80}")
        print(f"PHASE {phase_num}/6: {phase['name']}")
        print(f"{'='*80}")
        print(f"Description: {phase['description']}")
        print(f"Script: {phase['script']}")
        print(f"Status: {'CRITICAL' if phase['critical'] else 'OPTIONAL'}")
        print(f"{'='*80}")
        
        logging.info(f"Starting Phase {phase_num}: {phase['name']}")
        
        # Setup output directory for phases 2-6
        output_dir = None
        if phase_num > 1:
            output_dir = self.setup_phase_directory(phase_num)
        
        # Execute the script
        script_path = self.project_root / phase['script']
        if not script_path.exists():
            error_msg = f"Script not found: {script_path}"
            logging.error(error_msg)
            return False, error_msg
        
        start_time = datetime.datetime.now()
        try:
            logging.info(f"Executing: python3 {phase['script']}")
            result = subprocess.run(
                ['python3', str(script_path)],
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )
            
            duration = (datetime.datetime.now() - start_time).total_seconds()
            
            if result.returncode == 0:
                logging.info(f"✅ {phase['script']} completed successfully")
                logging.info(f"✅ Phase {phase_num} completed in {duration:.2f} seconds")
                
                # Copy results to organized structure
                if phase_num > 1 and output_dir:
                    self.copy_phase_results(phase_num, output_dir)
                
                self.results[phase_num] = {
                    'status': 'SUCCESS',
                    'duration': duration,
                    'output': result.stdout,
                    'error': result.stderr
                }
                return True, result.stdout
                
            else:
                error_msg = f"Script failed with return code {result.returncode}"
                logging.error(f"❌ {phase['script']} failed: {error_msg}")
                
                # Special handling for dependency check with GPU issues
                if phase_num == 1 and ('thundersvm' in result.stderr.lower() or 'cuda' in result.stderr.lower()):
                    logging.warning("⚠️ Dependency check failed due to ThunderSVM/CUDA issues")
                    logging.warning("Continuing with CPU-only execution (this is normal)")
                    self.results[phase_num] = {
                        'status': 'SUCCESS_WITH_WARNINGS',
                        'duration': duration,
                        'output': result.stdout,
                        'error': result.stderr
                    }
                    return True, result.stdout
                
                # Special handling for DLNID plotting issues
                if phase_num == 3 and 'qt.qpa.plugin' in result.stderr:
                    logging.warning("⚠️ DLNID plotting failed due to Qt issues")
                    logging.warning("Attempting to copy results despite plotting failure...")
                    if output_dir:
                        self.copy_phase_results(phase_num, output_dir)
                        if self.validate_phase_output(phase_num):
                            logging.info("✅ Main results found despite plotting failure - marking as success with warnings")
                            self.results[phase_num] = {
                                'status': 'SUCCESS_WITH_WARNINGS',
                                'duration': duration,
                                'output': result.stdout,
                                'error': result.stderr
                            }
                            return True, result.stdout
                
                self.results[phase_num] = {
                    'status': 'ERROR',
                    'duration': duration,
                    'output': result.stdout,
                    'error': result.stderr
                }
                return False, result.stderr
                
        except subprocess.TimeoutExpired:
            error_msg = f"Script timed out after 1 hour"
            logging.error(f"❌ {phase['script']} {error_msg}")
            self.results[phase_num] = {
                'status': 'TIMEOUT',
                'duration': 3600,
                'output': '',
                'error': error_msg
            }
            return False, error_msg
            
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            logging.error(f"❌ {phase['script']} {error_msg}")
            self.results[phase_num] = {
                'status': 'ERROR',
                'duration': 0,
                'output': '',
                'error': error_msg
            }
            return False, error_msg
    
    def copy_phase_results(self, phase_num, output_dir):
        """Copy results from script-specific locations to organized structure"""
        import shutil
        
        try:
            if phase_num == 2:  # GAN
                source_dir = self.project_root / "generated_packets"
                if source_dir.exists():
                    for item in source_dir.iterdir():
                        if item.is_file():
                            shutil.copy2(item, output_dir)
                    logging.info(f"📋 Copied GAN results to {output_dir}")
                    
            elif phase_num == 3:  # DLNID
                # Find the most recent DLNID results directory
                dlnid_dirs = list(self.project_root.glob("dlnid_results_*"))
                if dlnid_dirs:
                    latest_dir = max(dlnid_dirs, key=os.path.getctime)
                    for item in latest_dir.iterdir():
                        if item.is_file():
                            shutil.copy2(item, output_dir)
                        elif item.is_dir():
                            shutil.copytree(item, output_dir / item.name)
                    logging.info(f"📋 Copied DLNID results to {output_dir}")
                    
            elif phase_num == 4:  # LS-SVM
                source_dir = self.project_root / "lssvm_fast_results"
                if source_dir.exists():
                    for item in source_dir.iterdir():
                        if item.is_file():
                            shutil.copy2(item, output_dir)
                        elif item.is_dir():
                            shutil.copytree(item, output_dir / item.name)
                    logging.info(f"📋 Copied LS-SVM results to {output_dir}")
                    
            elif phase_num == 5:  # Comparison
                comparison_dirs = list(self.project_root.glob("comparison_results/comparison_*"))
                if comparison_dirs:
                    latest_dir = max(comparison_dirs, key=os.path.getctime)
                    for item in latest_dir.iterdir():
                        if item.is_file():
                            shutil.copy2(item, output_dir)
                    logging.info(f"📋 Copied comparison results to {output_dir}")
                    
            elif phase_num == 6:  # Evaluation
                evaluator_dirs = list(self.project_root.glob("evaluator_results/eval_*"))
                if evaluator_dirs:
                    latest_dir = max(evaluator_dirs, key=os.path.getctime)
                    for item in latest_dir.iterdir():
                        if item.is_file():
                            shutil.copy2(item, output_dir)
                    logging.info(f"📋 Copied evaluation results to {output_dir}")
                    
        except Exception as e:
            logging.error(f"Failed to copy results for phase {phase_num}: {e}")
    
    def validate_phase_output(self, phase_num):
        """Validate that phase produced expected output"""
        phase = self.phases[phase_num]
        if 'output_dir' in phase:
            output_path = self.results_root / phase['output_dir']
            if output_path.exists() and any(output_path.iterdir()):
                file_count = len(list(output_path.iterdir()))
                logging.info(f"✅ Phase {phase_num} output validated: {file_count} files in {output_path}")
                return True
            else:
                logging.error(f"❌ Phase {phase_num} output not found: {output_path}")
                return False
        return True  # No specific output validation required
    
    def cleanup_temp_directories(self):
        """Clean up temporary directories created by individual scripts"""
        temp_patterns = [
            "dlnid_results_*",
            "comparison_results",
            "evaluator_results"
        ]
        
        for pattern in temp_patterns:
            for path in self.project_root.glob(pattern):
                if path.is_dir():
                    shutil.rmtree(path)
                    logging.info(f"🧹 Cleaned up temporary directory: {path}")
    
    def generate_summary_report(self):
        """Generate comprehensive summary report"""
        end_time = datetime.datetime.now()
        total_duration = (end_time - self.start_time).total_seconds()
        
        successful_phases = sum(1 for r in self.results.values() 
                              if r['status'] in ['SUCCESS', 'SUCCESS_WITH_WARNINGS'])
        failed_phases = len(self.results) - successful_phases
        
        report = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                           PIPELINE EXECUTION SUMMARY                        ║
╚══════════════════════════════════════════════════════════════════════════════╝

Execution Time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}
Total Duration: {total_duration:.2f} seconds ({total_duration/60:.1f} minutes)

PHASE RESULTS:
{'='*80}

"""
        
        for phase_num, phase in self.phases.items():
            if phase_num in self.results:
                result = self.results[phase_num]
                status_icon = "✅" if result['status'] == 'SUCCESS' else "⚠️" if result['status'] == 'SUCCESS_WITH_WARNINGS' else "❌"
                report += f"Phase {phase_num}: {phase['name']}\n"
                report += f"  Status: {status_icon} {result['status']}\n"
                report += f"  Duration: {result['duration']:.2f} seconds\n"
                report += f"  Script: {phase['script']}\n"
                if result['status'] == 'ERROR':
                    report += f"  Error: {result['error'][:100]}...\n"
                report += "\n"
        
        report += f"""
{'='*80}
SUMMARY STATISTICS:
  Total Phases: {len(self.phases)}
  Successful: {successful_phases}
  Failed: {failed_phases}
  Success Rate: {(successful_phases/len(self.phases)*100):.1f}%

OUTPUT DIRECTORIES:
  Main Results: pipeline_results/
  ├── phase_01_dependencies/     (Dependency check results)
  ├── phase_02_gan_packets/      (GAN-generated synthetic packets)
  ├── phase_03_dlnid_model/      (Deep learning NIDS model & results)
  ├── phase_04_lssvm_model/      (Traditional ML NIDS model & results)
  ├── phase_05_comparison/       (Model comparison charts & tables)
  └── phase_06_evaluation/       (Adversarial evaluation & explanations)

{'='*80}
"""
        
        return report
    
    def save_results_json(self):
        """Save detailed results to JSON file"""
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        json_file = f"pipeline_results_{timestamp}.json"
        
        results_data = {
            'execution_info': {
                'start_time': self.start_time.isoformat(),
                'end_time': datetime.datetime.now().isoformat(),
                'total_duration': (datetime.datetime.now() - self.start_time).total_seconds()
            },
            'phases': {}
        }
        
        for phase_num, result in self.results.items():
            results_data['phases'][phase_num] = {
                'name': self.phases[phase_num]['name'],
                'status': result['status'],
                'duration': result['duration'],
                'output': result['output'][:1000] if result['output'] else '',  # Truncate for JSON
                'error': result['error'][:1000] if result['error'] else ''
            }
        
        with open(json_file, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        logging.info(f"📊 Detailed results saved to: {json_file}")
        return json_file
    
    def run_pipeline(self):
        """Run the complete NIDS pipeline"""
        self.print_banner()
        
        logging.info("🚀 Starting NIDS Pipeline Execution")
        
        # Execute all phases
        for phase_num in sorted(self.phases.keys()):
            success, output = self.execute_phase(phase_num)
            
            if not success and self.phases[phase_num]['critical']:
                logging.error(f"💥 Critical phase {phase_num} failed: {output}")
                logging.error("💥 Pipeline stopped at critical phase")
                break
        
        # Clean up temporary directories
        self.cleanup_temp_directories()
        
        # Generate and display summary
        summary = self.generate_summary_report()
        print(summary)
        
        # Save detailed results
        json_file = self.save_results_json()
        
        # Final status
        successful_phases = sum(1 for r in self.results.values() 
                              if r['status'] in ['SUCCESS', 'SUCCESS_WITH_WARNINGS'])
        total_phases = len(self.phases)
        
        if successful_phases == total_phases:
            print("\n🎉 NIDS Pipeline completed successfully!")
            print("📁 Check the organized results in pipeline_results/:")
            print("   - phase_01_dependencies/     (Dependency check results)")
            print("   - phase_02_gan_packets/      (GAN-generated synthetic packets)")
            print("   - phase_03_dlnid_model/      (Deep learning NIDS model & results)")
            print("   - phase_04_lssvm_model/      (Traditional ML NIDS model & results)")
            print("   - phase_05_comparison/       (Model comparison charts & tables)")
            print("   - phase_06_evaluation/       (Adversarial evaluation & explanations)")
            return True
        else:
            failed_count = total_phases - successful_phases
            print(f"\n⚠️ NIDS Pipeline completed with {failed_count} failed phases")
            print("📋 Check the log file 'main_pipeline.log' for details")
            return False

def main():
    """Main entry point"""
    try:
        pipeline = NIDSPipeline()
        success = pipeline.run_pipeline()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️ Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n💥 Unexpected error: {e}")
        logging.error(f"Unexpected error in main: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
