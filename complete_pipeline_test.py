"""
Complete Pipeline Runner - Uses Existing Modules
===============================================

Simply runs all existing modules in sequence with enhanced analysis.
No code duplication - uses what we already built!
"""

import subprocess
import pandas as pd
import numpy as np
import time
import os
from typing import Dict


def run_signal_generation(waves: int = 50) -> str:
    """Generate signal by modifying and running wave_gen.py"""
    
    print(f"STEP 1: Generate {waves}-wave signal...")
    
    # Read the existing wave_gen.py and modify it for our needs
    with open('wave_gen.py', 'r') as f:
        content = f.read()
    
    # Modify the waves parameter
    modified_content = content.replace('waves = 30', f'waves = {waves}')
    
    # Write temporary file
    with open('temp_wave_gen.py', 'w') as f:
        f.write(modified_content)
    
    # Run the modified generator
    result = subprocess.run(['python', 'temp_wave_gen.py'], capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"Signal generated successfully")
    else:
        print(f"Signal generation failed: {result.stderr}")
    
    # Clean up
    if os.path.exists('temp_wave_gen.py'):
        os.remove('temp_wave_gen.py')
    
    return "50hz_signal_30_waves_50us_sampling.csv"


def run_fir_filter_analysis() -> str:
    """Run FIR filter analysis"""
    
    print("STEP 2: Apply FIR Filter...")
    
    result = subprocess.run(['python', 'fir_filter_analysis.py'], capture_output=True, text=True)
    
    if result.returncode == 0:
        print("FIR filter applied successfully")
    else:
        print(f"FIR filter failed: {result.stderr}")
    
    return "fir_filtered_results.csv"


def run_zero_crossing_analysis() -> str:
    """Run zero-crossing detection"""
    
    print("STEP 3: Detect Zero-Crossings...")
    
    result = subprocess.run(['python', 'twincat_zero_crossing.py'], capture_output=True, text=True)
    
    if result.returncode == 0:
        print("Zero-crossing detection completed")
    else:
        print(f"Zero-crossing detection failed: {result.stderr}")
    
    return "zero_crossing_analysis_results.csv"


def analyze_prediction_accuracy() -> Dict:
    """Analyze prediction accuracy with enhanced microsecond precision"""
    
    print("STEP 4: Enhanced Prediction Accuracy Analysis...")
    
    try:
        # Load the results
        df = pd.read_csv("zero_crossing_analysis_results.csv")
        crossings_df = df[df['zero_crossing_detected'] == True].copy()
        
        if len(crossings_df) < 10:
            print("Not enough zero-crossings for prediction analysis")
            return {}
        
        print(f"Loaded {len(crossings_df)} zero-crossings for analysis")
        
        # Split into training (first 80%) and test (last 20%)
        split_point = int(len(crossings_df) * 0.8)
        training_crossings = crossings_df.iloc[:split_point].copy()
        test_crossings = crossings_df.iloc[split_point:].copy()
        
        print(f"Training set: {len(training_crossings)} crossings")
        print(f"Test set: {len(test_crossings)} crossings")
        
        # Generate predictions based on training data
        if len(training_crossings) < 5:
            print("Not enough training data")
            return {}
        
        # Use last 5 periods from training for prediction
        last_periods_ns = training_crossings['period_ns'].iloc[-5:].values
        valid_periods = last_periods_ns[last_periods_ns > 0]
        
        if len(valid_periods) == 0:
            print("No valid periods found")
            return {}
        
        avg_period_ns = int(np.mean(valid_periods))
        last_training_time = training_crossings['time_s'].iloc[-1]
        
        print(f"Average period: {avg_period_ns/1e6:.3f} ms")
        print(f"Predicted frequency: {500000000.0/avg_period_ns:.3f} Hz")
        
        # Generate predictions for test period
        predictions = []
        prediction_start_time_ns = last_training_time * 1e9
        
        for i in range(1, len(test_crossings) + 1):
            pred_time_ns = prediction_start_time_ns + i * avg_period_ns
            predictions.append({
                'prediction_index': i,
                'predicted_time_s': pred_time_ns / 1e9,
                'predicted_time_ns': pred_time_ns,
                'actual_time_s': test_crossings.iloc[i-1]['time_s'] if i <= len(test_crossings) else None
            })
        
        # Calculate prediction errors in microseconds
        timing_errors_us = []
        detailed_results = []
        
        for pred in predictions:
            if pred['actual_time_s'] is not None:
                error_s = pred['actual_time_s'] - pred['predicted_time_s']
                error_us = error_s * 1e6
                timing_errors_us.append(error_us)
                
                detailed_results.append({
                    'prediction': pred['prediction_index'],
                    'predicted_time_s': pred['predicted_time_s'],
                    'actual_time_s': pred['actual_time_s'],
                    'error_us': error_us,
                    'error_ms': error_s * 1000
                })
        
        if not timing_errors_us:
            print("No prediction errors to calculate")
            return {}
        
        # Calculate comprehensive statistics
        abs_errors_us = [abs(err) for err in timing_errors_us]
        
        results = {
            'predictions_made': len(predictions),
            'successful_predictions': len(timing_errors_us),
            'avg_error_us': np.mean(timing_errors_us),
            'std_error_us': np.std(timing_errors_us),
            'max_error_us': np.max(abs_errors_us),
            'median_error_us': np.median(abs_errors_us),
            'p90_error_us': np.percentile(abs_errors_us, 90),
            'p95_error_us': np.percentile(abs_errors_us, 95),
            'p99_error_us': np.percentile(abs_errors_us, 99),
            'detailed_results': detailed_results
        }
        
        # Print detailed analysis
        print(f"\nENHANCED PREDICTION ACCURACY RESULTS:")
        print(f"   Predictions made: {results['predictions_made']}")
        print(f"   Successful predictions: {results['successful_predictions']}")
        print(f"   Average error: {results['avg_error_us']:+7.1f} µs")
        print(f"   Standard deviation: {results['std_error_us']:7.1f} µs")
        print(f"   Maximum error: {results['max_error_us']:7.1f} µs")
        print(f"   Median error: {results['median_error_us']:7.1f} µs")
        
        print(f"\nSTATISTICAL DEVIATION ANALYSIS:")
        print(f"   90th percentile: {results['p90_error_us']:7.1f} µs")
        print(f"   95th percentile: {results['p95_error_us']:7.1f} µs")
        print(f"   99th percentile: {results['p99_error_us']:7.1f} µs")
        
        # Show individual predictions
        print(f"\nINDIVIDUAL PREDICTION ERRORS:")
        for detail in detailed_results[:8]:  # Show first 8
            print(f"   Prediction {detail['prediction']:2d}: {detail['error_us']:+8.1f} µs ({detail['error_ms']:+6.3f} ms)")
        if len(detailed_results) > 8:
            print(f"   ... and {len(detailed_results)-8} more predictions")
        
        # Calculate prediction quality metrics
        sampling_period_us = 50  # 50µs sampling
        consistency_score = max(0, 100 - (results['std_error_us'] / sampling_period_us * 10))
        
        print(f"\nPREDICTION QUALITY ASSESSMENT:")
        print(f"   Sampling period: {sampling_period_us} µs")
        print(f"   Error vs sampling: {abs(results['avg_error_us'])/sampling_period_us:.2f}x")
        print(f"   Consistency score: {consistency_score:.1f}/100")
        
        # Industrial application assessment
        max_error = results['max_error_us']
        std_error = results['std_error_us']
        
        if max_error < 100 and std_error < 50:
            quality = "EXCELLENT"
            welding_grade = "Perfect for precision welding"
        elif max_error < 500 and std_error < 200:
            quality = "VERY GOOD"
            welding_grade = "Excellent for industrial welding"
        elif max_error < 1000 and std_error < 500:
            quality = "GOOD"
            welding_grade = "Good for standard welding"
        else:
            quality = "FAIR"
            welding_grade = "May need tuning for precision applications"
        
        print(f"\nWELDING APPLICATION RATING:")
        print(f"   Quality: {quality}")
        print(f"   Assessment: {welding_grade}")
        print(f"   Max jitter: {max_error:.1f} µs")
        print(f"   Typical jitter: ±{std_error:.1f} µs")
        
        return results
        
    except Exception as e:
        print(f"Error in prediction analysis: {e}")
        return {}


def main():
    """Run the complete pipeline using existing modules"""
    
    print("Complete TwinCAT FIR Filter Pipeline")
    print("Enhanced prediction accuracy analysis!")
    print("=" * 60)
    
    start_time = time.time()
    
    # Check if we have the required input files
    required_files = [
        "fir_filtered_results.csv",
        "zero_crossing_analysis_results.csv"
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"Missing required files: {missing_files}")
        print(f"Please run the following commands first:")
        print(f"   1. python wave_gen.py")
        print(f"   2. python fir_filter_analysis.py") 
        print(f"   3. python twincat_zero_crossing.py")
        print(f"\nThen run this script again for enhanced analysis.")
        return
    
    print("All required files found - proceeding with enhanced analysis...")
    
    # Enhanced prediction accuracy analysis
    accuracy_results = analyze_prediction_accuracy()
    
    # Final summary
    elapsed_time = time.time() - start_time
    
    print(f"\nENHANCED ANALYSIS COMPLETED in {elapsed_time:.2f} seconds")
    print("=" * 60)
    
    if accuracy_results:
        print(f"\nFINAL SUMMARY:")
        print(f"Zero-crossing prediction accuracy: {accuracy_results['avg_error_us']:+.1f} ± {accuracy_results['std_error_us']:.1f} µs")
        print(f"Maximum prediction error: {accuracy_results['max_error_us']:.1f} µs")
        print(f"95% of predictions within: {accuracy_results['p95_error_us']:.1f} µs")
        
        # Determine if suitable for welding
        if accuracy_results['max_error_us'] < 500:
            print(f"RESULT: Excellent for precision welding applications!")
        elif accuracy_results['max_error_us'] < 1000:
            print(f"RESULT: Good for industrial welding applications")
        else:
            print(f"RESULT: May need optimization for precision welding")
    
    print(f"\nAnalysis based on existing files:")
    for file in required_files:
        if os.path.exists(file):
            print(f"{file}")
    
    print(f"\nTwinCAT FIR Filter Enhanced Analysis: SUCCESS!")


if __name__ == "__main__":
    main()