"""
TwinCAT FIR Filter Pipeline Runner
=================================

Interactive menu to run complete analysis pipeline with different signal types.
Automatically runs all modules in sequence and cleans up old files.
"""

import os
import subprocess
import sys
import glob
import time


def clean_directory():
    """Clean up generated files from previous runs"""
    
    print("Cleaning up previous analysis files...")
    
    # Files to clean up
    cleanup_patterns = [
        "*.html",
        "*_results.csv",
        "*_summary.csv", 
        "*_crossings.csv",
        "fir_filtered_results.csv",
        "zero_crossing_analysis_results.csv"
    ]
    
    cleaned_files = []
    for pattern in cleanup_patterns:
        files = glob.glob(pattern)
        for file in files:
            try:
                os.remove(file)
                cleaned_files.append(file)
            except OSError as e:
                print(f"   Warning: Could not remove {file}: {e}")
    
    if cleaned_files:
        print(f"   Removed {len(cleaned_files)} files:")
        for file in cleaned_files:
            print(f"     - {file}")
    else:
        print("   No files to clean up.")
    
    print()


def run_command(command, description):
    """Run a command and handle errors"""
    
    print(f"{description}...")
    
    try:
        result = subprocess.run([sys.executable, command], 
                              capture_output=True, text=True, check=True)
        
        # Print last few lines of output for feedback
        if result.stdout:
            lines = result.stdout.strip().split('\n')
            # Show last 3 lines or key success indicators
            for line in lines:
                if any(indicator in line for indicator in ["Y", "X", "D", "SUCCESS", "Complete"]):
                    print(f"   {line}")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"   Error running {command}:")
        print(f"   {e.stderr}")
        return False
    except FileNotFoundError:
        print(f"   File not found: {command}")
        return False


def run_pipeline(signal_type):
    """Run the complete analysis pipeline"""
    
    signal_generators = {
        1: ("perfect_wave_generator.py", "Perfect 50Hz Signal"),
        2: ("near_perfect_wave_generator.py", "Near-Perfect 50Hz Signal"),
        3: ("pure_harmonic_wave_generator.py", "Pure 3rd Harmonic Signal"),
        4: ("wave_gen.py", "Realistic 50Hz Signal")
    }
    
    if signal_type not in signal_generators:
        print("Invalid signal type selection")
        return False
    
    generator_file, generator_name = signal_generators[signal_type]
    
    print(f"Running Complete TwinCAT FIR Filter Pipeline")
    print(f"Signal Type: {generator_name}")
    print("=" * 60)
    
    # Pipeline steps
    steps = [
        (generator_file, f"Generate {generator_name}"),
        ("fir_filter_analysis.py", "Apply TwinCAT FIR Filter"),
        ("twincat_zero_crossing.py", "Detect Zero-Crossings"), 
        ("clean_plots_generator.py", "Create Clean Analysis Plots"),
        ("complete_pipeline_test.py", "Enhanced Prediction Analysis")
    ]
    
    # Track timing and success
    start_time = time.time()
    completed_steps = 0
    
    for step_file, step_description in steps:
        if not os.path.exists(step_file):
            print(f"   Warning: {step_file} not found, skipping...")
            continue
            
        if run_command(step_file, step_description):
            completed_steps += 1
        else:
            print(f"   Pipeline stopped at: {step_description}")
            break
    
    # Final summary
    elapsed_time = time.time() - start_time
    
    print(f"\nPipeline Summary:")
    print(f"   Steps completed: {completed_steps}/{len(steps)}")
    print(f"   Total time: {elapsed_time:.1f} seconds")
    print(f"   Signal type: {generator_name}")
    
    if completed_steps == len(steps):
        print(f"   Status: Complete Success!")
        
        # List generated files
        print(f"\nGenerated Files:")
        output_files = [
            "50hz_signal_30_waves_50us_sampling.csv",
            "fir_filtered_results.csv",
            "zero_crossing_analysis_results.csv",
            "clean_fir_analysis.html",
            "twincat_zero_crossing_analysis.html"
        ]
        
        for file in output_files:
            if os.path.exists(file):
                print(f"   {file}")
            else:
                print(f"   {file} (missing)")
                
    else:
        print(f"   Status: Partial completion")
    
    return completed_steps == len(steps)


def show_menu():
    """Display the interactive menu"""
    
    print("\n" + "="*60)
    print("TwinCAT FIR Filter Pipeline Runner")
    print("="*60)
    print()
    print("Choose signal type for analysis:")
    print()
    print("1. Perfect Signal")
    print("   - Mathematically perfect 50Hz sine wave")
    print("   - Zero noise, zero disturbances") 
    print("   - Expected result: 0.0 µs prediction error")
    print()
    print("2. Near-Perfect Signal")
    print("   - Good quality with moderate imperfections")
    print("   - 2% noise, ±0.05Hz drift, phase jitter")
    print("   - Expected result: 5-20 µs prediction error")
    print()
    print("3. Pure 3rd Harmonic Signal")
    print("   - Perfect 50Hz with ONLY 3rd harmonic (150Hz)")
    print("   - 10% harmonic amplitude, no noise, no drift")
    print("   - Expected result: 10-30 µs prediction error")
    print()
    print("4. Realistic Signal")
    print("   - Industrial conditions with disturbances")
    print("   - Voltage drops, harmonics, noise, drift")
    print("   - Expected result: 50-100 µs prediction error")
    print()
    print("5. Clean Directory Only")
    print("   - Remove all generated files")
    print("   - Reset for fresh analysis")
    print()
    print("0. Exit")
    print()


def main():
    """Main interactive loop"""
    
    print("🔧 TwinCAT FIR Filter Analysis Pipeline")
    print("Automated execution of complete analysis workflow")
    
    while True:
        show_menu()
        
        try:
            choice = input("Enter your choice (0-5): ").strip()
            
            if choice == '0':
                print("\nGoodbye!")
                break
                
            elif choice == '5':
                print()
                clean_directory()
                input("Press Enter to continue...")
                continue
                
            elif choice in ['1', '2', '3', '4']:
                signal_type = int(choice)
                print()
                
                # Ask about cleaning first
                clean_first = input("Clean directory before starting? (y/n): ").strip().lower()
                if clean_first in ['y', 'yes']:
                    clean_directory()
                
                # Run the pipeline
                success = run_pipeline(signal_type)
                
                if success:
                    print(f"\nAnalysis complete! Check the generated HTML files for results.")
                else:
                    print(f"\nPipeline completed with issues. Check error messages above.")
                
                input("\nPress Enter to continue...")
                
            else:
                print(f"\nInvalid choice: {choice}")
                input("Press Enter to continue...")
                
        except KeyboardInterrupt:
            print(f"\n\nInterrupted by user. Goodbye!")
            break
        except ValueError:
            print(f"\nPlease enter a number (0-5)")
            input("Press Enter to continue...")
        except Exception as e:
            print(f"\nUnexpected error: {e}")
            input("Press Enter to continue...")


if __name__ == "__main__":
    main()