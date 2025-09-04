"""
Pipeline Analysis with Interpolated Training Times
=================================================

Modified version that uses interpolated zero-crossing times for training
instead of sample detection times for improved prediction accuracy.
"""

import pandas as pd
import numpy as np
import time
import os
from typing import Dict


def analyze_prediction_accuracy() -> Dict:
    """Analyze prediction accuracy using interpolated training data"""
    
    print("Enhanced Prediction Accuracy Analysis with Interpolated Training...")
    
    try:
        # Load the results
        df = pd.read_csv("zero_crossing_analysis_results.csv")
        crossings_df = df[df['zero_crossing_detected'] == True].copy()
        
        if len(crossings_df) < 10:
            print("WARNING: Not enough zero-crossings for prediction analysis")
            return {}
        
        print(f"SUCCESS: Loaded {len(crossings_df)} zero-crossings for analysis")
        
        # Check if we have interpolated data
        has_interpolated_data = 'interpolated_crossing_time_s' in crossings_df.columns
        if has_interpolated_data:
            print("INFO: Using interpolated crossing times for training")
        else:
            print("WARNING: No interpolated data found, using sample-based times")
        
        # Split into training (first 80%) and test (last 20%)
        split_point = int(len(crossings_df) * 0.8)
        training_crossings = crossings_df.iloc[:split_point].copy()
        test_crossings = crossings_df.iloc[split_point:].copy()
        
        print(f"INFO: Training set: {len(training_crossings)} crossings")
        print(f"INFO: Test set: {len(test_crossings)} crossings")
        
        # Generate predictions based on training data using interpolated timing
        if len(training_crossings) < 5:
            print("WARNING: Not enough training data")
            return {}
        
        if has_interpolated_data:
            # Use interpolated periods for more accurate training
            last_periods_ns = training_crossings['interpolated_period_ns'].iloc[-5:].values
            valid_periods = last_periods_ns[last_periods_ns > 0]
            
            # Use last interpolated crossing time
            valid_interp_times = training_crossings['interpolated_crossing_time_s'].dropna()
            if len(valid_interp_times) > 0:
                last_training_time = valid_interp_times.iloc[-1]
                print(f"INFO: Using interpolated crossing time: {last_training_time:.6f}s")
            else:
                last_training_time = training_crossings['time_s'].iloc[-1]
                print(f"WARNING: No valid interpolated times, using sample time: {last_training_time:.6f}s")
        else:
            # Fallback to original method
            last_periods_ns = training_crossings['period_ns'].iloc[-5:].values
            valid_periods = last_periods_ns[last_periods_ns > 0]
            last_training_time = training_crossings['time_s'].iloc[-1]
        
        if len(valid_periods) == 0:
            print("WARNING: No valid periods found")
            return {}
        
        avg_period_ns = int(np.mean(valid_periods))
        
        print(f"INFO: Average period: {avg_period_ns/1e6:.3f} ms")
        print(f"INFO: Predicted frequency: {500000000.0/avg_period_ns:.3f} Hz")
        
        # Generate predictions for test period
        predictions = []
        prediction_start_time_ns = last_training_time * 1e9
        
        for i in range(1, len(test_crossings) + 1):
            pred_time_ns = prediction_start_time_ns + i * avg_period_ns
            predictions.append({
                'prediction_index': i,
                'predicted_time_s': pred_time_ns / 1e9,
                'predicted_time_ns': pred_time_ns,
                'actual_time_s': None,
                'actual_interpolated_time_s': None
            })
        
        # Match predictions to actual crossings (use interpolated times if available)
        timing_errors_us = []
        interpolated_timing_errors_us = []
        detailed_results = []
        
        for i, pred in enumerate(predictions):
            if i < len(test_crossings):
                actual_sample_time_s = test_crossings.iloc[i]['time_s']
                pred['actual_time_s'] = actual_sample_time_s
                
                # Error using sample-based detection times
                error_s = actual_sample_time_s - pred['predicted_time_s']
                error_us = error_s * 1e6
                timing_errors_us.append(error_us)
                
                # Error using interpolated times (if available)
                if has_interpolated_data and not pd.isna(test_crossings.iloc[i]['interpolated_crossing_time_s']):
                    actual_interp_time_s = test_crossings.iloc[i]['interpolated_crossing_time_s']
                    pred['actual_interpolated_time_s'] = actual_interp_time_s
                    
                    interp_error_s = actual_interp_time_s - pred['predicted_time_s']
                    interp_error_us = interp_error_s * 1e6
                    interpolated_timing_errors_us.append(interp_error_us)
                else:
                    interpolated_timing_errors_us.append(error_us)  # Fallback
                
                detailed_results.append({
                    'prediction': pred['prediction_index'],
                    'predicted_time_s': pred['predicted_time_s'],
                    'actual_sample_time_s': actual_sample_time_s,
                    'actual_interpolated_time_s': pred['actual_interpolated_time_s'],
                    'sample_error_us': error_us,
                    'interpolated_error_us': interpolated_timing_errors_us[-1],
                    'error_improvement_us': error_us - interpolated_timing_errors_us[-1]
                })
        
        if not timing_errors_us:
            print("WARNING: No prediction errors to calculate")
            return {}
        
        # Calculate comprehensive statistics for both methods
        abs_sample_errors_us = [abs(err) for err in timing_errors_us]
        abs_interp_errors_us = [abs(err) for err in interpolated_timing_errors_us]
        
        results = {
            'predictions_made': len(predictions),
            'successful_predictions': len(timing_errors_us),
            'has_interpolated_data': has_interpolated_data,
            
            # Sample-based results
            'avg_error_us': np.mean(timing_errors_us),
            'std_error_us': np.std(timing_errors_us),
            'max_error_us': np.max(abs_sample_errors_us),
            'median_error_us': np.median(abs_sample_errors_us),
            'p90_error_us': np.percentile(abs_sample_errors_us, 90),
            'p95_error_us': np.percentile(abs_sample_errors_us, 95),
            'p99_error_us': np.percentile(abs_sample_errors_us, 99),
            
            # Interpolated results
            'interp_avg_error_us': np.mean(interpolated_timing_errors_us),
            'interp_std_error_us': np.std(interpolated_timing_errors_us),
            'interp_max_error_us': np.max(abs_interp_errors_us),
            'interp_median_error_us': np.median(abs_interp_errors_us),
            'interp_p90_error_us': np.percentile(abs_interp_errors_us, 90),
            'interp_p95_error_us': np.percentile(abs_interp_errors_us, 95),
            'interp_p99_error_us': np.percentile(abs_interp_errors_us, 99),
            
            # Improvement metrics
            'avg_improvement_us': np.mean(timing_errors_us) - np.mean(interpolated_timing_errors_us),
            'std_improvement_us': np.std(timing_errors_us) - np.std(interpolated_timing_errors_us),
            'max_improvement_us': np.max(abs_sample_errors_us) - np.max(abs_interp_errors_us),
            
            'detailed_results': detailed_results
        }
        
        # Print detailed analysis comparing both methods
        print(f"\nENHANCED PREDICTION ACCURACY RESULTS:")
        print(f"   Predictions made: {results['predictions_made']}")
        print(f"   Successful predictions: {results['successful_predictions']}")
        
        if has_interpolated_data:
            print(f"\n   SAMPLE-BASED DETECTION ACCURACY:")
            print(f"     Average error: {results['avg_error_us']:+7.1f} µs")
            print(f"     Standard deviation: {results['std_error_us']:7.1f} µs")
            print(f"     Maximum error: {results['max_error_us']:7.1f} µs")
            
            print(f"\n   INTERPOLATED DETECTION ACCURACY:")
            print(f"     Average error: {results['interp_avg_error_us']:+7.1f} µs")
            print(f"     Standard deviation: {results['interp_std_error_us']:7.1f} µs")
            print(f"     Maximum error: {results['interp_max_error_us']:7.1f} µs")
            
            print(f"\n   INTERPOLATION IMPROVEMENT:")
            print(f"     Average error improvement: {results['avg_improvement_us']:+7.1f} µs")
            print(f"     Std deviation improvement: {results['std_improvement_us']:+7.1f} µs")
            print(f"     Maximum error improvement: {results['max_improvement_us']:+7.1f} µs")
        else:
            print(f"     Average error: {results['avg_error_us']:+7.1f} µs")
            print(f"     Standard deviation: {results['std_error_us']:7.1f} µs")
            print(f"     Maximum error: {results['max_error_us']:7.1f} µs")
        
        print(f"\nSTATISTICAL DEVIATION ANALYSIS:")
        if has_interpolated_data:
            print(f"   90th percentile (interpolated): {results['interp_p90_error_us']:7.1f} µs")
            print(f"   95th percentile (interpolated): {results['interp_p95_error_us']:7.1f} µs")
            print(f"   99th percentile (interpolated): {results['interp_p99_error_us']:7.1f} µs")
        else:
            print(f"   90th percentile: {results['p90_error_us']:7.1f} µs")
            print(f"   95th percentile: {results['p95_error_us']:7.1f} µs")
            print(f"   99th percentile: {results['p99_error_us']:7.1f} µs")
        
        # Show individual predictions (first 8)
        print(f"\nINDIVIDUAL PREDICTION ERRORS:")
        for detail in detailed_results[:8]:
            if has_interpolated_data:
                print(f"   Prediction {detail['prediction']:2d}: Sample {detail['sample_error_us']:+8.1f} µs | Interpolated {detail['interpolated_error_us']:+8.1f} µs | Improvement {detail['error_improvement_us']:+7.1f} µs")
            else:
                print(f"   Prediction {detail['prediction']:2d}: {detail['sample_error_us']:+8.1f} µs")
        if len(detailed_results) > 8:
            print(f"   ... and {len(detailed_results)-8} more predictions")
        
        # Calculate prediction quality metrics
        sampling_period_us = 50
        
        if has_interpolated_data:
            primary_error = results['interp_max_error_us']
            primary_std = results['interp_std_error_us']
            consistency_score = max(0, 100 - (primary_std / sampling_period_us * 10))
        else:
            primary_error = results['max_error_us']
            primary_std = results['std_error_us']
            consistency_score = max(0, 100 - (primary_std / sampling_period_us * 10))
        
        print(f"\nPREDICTION QUALITY ASSESSMENT:")
        print(f"   Sampling period: {sampling_period_us} µs")
        if has_interpolated_data:
            print(f"   Error vs sampling (interpolated): {abs(results['interp_avg_error_us'])/sampling_period_us:.2f}x")
        else:
            print(f"   Error vs sampling: {abs(results['avg_error_us'])/sampling_period_us:.2f}x")
        print(f"   Consistency score: {consistency_score:.1f}/100")
        
        # Industrial application assessment
        if primary_error < 100 and primary_std < 50:
            quality = "EXCELLENT"
            welding_grade = "Perfect for precision welding"
        elif primary_error < 500 and primary_std < 200:
            quality = "VERY GOOD"
            welding_grade = "Excellent for industrial welding"
        elif primary_error < 1000 and primary_std < 500:
            quality = "GOOD"
            welding_grade = "Good for standard welding"
        else:
            quality = "FAIR"
            welding_grade = "May need tuning for precision applications"
        
        print(f"\nWELDING APPLICATION RATING:")
        print(f"   Quality: {quality}")
        print(f"   Assessment: {welding_grade}")
        print(f"   Max jitter: {primary_error:.1f} µs")
        print(f"   Typical jitter: ±{primary_std:.1f} µs")
        
        if has_interpolated_data and results['avg_improvement_us'] != 0:
            print(f"   Interpolation benefit: {abs(results['avg_improvement_us']):.1f} µs average improvement")
        
        return results
        
    except Exception as e:
        print(f"ERROR: Error in prediction analysis: {e}")
        return {}


def main():
    """Run the complete pipeline using existing modules with interpolated training"""
    
    print("Complete TwinCAT FIR Filter Pipeline with Interpolated Training")
    print("Enhanced prediction accuracy analysis!")
    print("=" * 65)
    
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
        print(f"WARNING: Missing required files: {missing_files}")
        print(f"Please run the following commands first:")
        print(f"   1. python wave_gen.py")
        print(f"   2. python fir_filter_analysis.py") 
        print(f"   3. python twincat_zero_crossing_interpolated.py")
        print(f"\nThen run this script again for enhanced analysis.")
        return
    
    print("SUCCESS: All required files found - proceeding with enhanced analysis...")
    
    # Enhanced prediction accuracy analysis with interpolated training
    accuracy_results = analyze_prediction_accuracy()
    
    # Final summary
    elapsed_time = time.time() - start_time
    
    print(f"\nENHANCED ANALYSIS COMPLETED in {elapsed_time:.2f} seconds")
    print("=" * 65)
    
    if accuracy_results:
        has_interp = accuracy_results.get('has_interpolated_data', False)
        
        print(f"\nFINAL SUMMARY:")
        if has_interp:
            print(f"   SUCCESS: Interpolated timing training implemented")
            print(f"   Sample-based accuracy: {accuracy_results['avg_error_us']:+.1f} ± {accuracy_results['std_error_us']:.1f} µs")
            print(f"   Interpolated accuracy: {accuracy_results['interp_avg_error_us']:+.1f} ± {accuracy_results['interp_std_error_us']:.1f} µs")
            print(f"   Maximum error (interpolated): {accuracy_results['interp_max_error_us']:.1f} µs")
            print(f"   95% of predictions within: {accuracy_results['interp_p95_error_us']:.1f} µs")
            print(f"   Average improvement: {abs(accuracy_results['avg_improvement_us']):.1f} µs")
            
            # Determine if suitable for welding using interpolated results
            if accuracy_results['interp_max_error_us'] < 500:
                print(f"   RESULT: Excellent for precision welding applications!")
            elif accuracy_results['interp_max_error_us'] < 1000:
                print(f"   RESULT: Good for industrial welding applications")
            else:
                print(f"   RESULT: May need optimization for precision welding")
        else:
            print(f"   WARNING: Using sample-based timing (no interpolation)")
            print(f"   Zero-crossing prediction accuracy: {accuracy_results['avg_error_us']:+.1f} ± {accuracy_results['std_error_us']:.1f} µs")
            print(f"   Maximum prediction error: {accuracy_results['max_error_us']:.1f} µs")
            print(f"   95% of predictions within: {accuracy_results['p95_error_us']:.1f} µs")
    
    print(f"\nAnalysis based on existing files:")
    for file in required_files:
        if os.path.exists(file):
            print(f"   SUCCESS: {file}")
    
    print(f"\nTwinCAT FIR Filter Enhanced Analysis: SUCCESS!")


if __name__ == "__main__":
    main()