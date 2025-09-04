"""
Clean Plots Generator with Interpolated Timing Support
====================================================== 

Creates professional plots comparing sample-based vs interpolated 
zero-crossing detection and training accuracy.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os


def calculate_dynamic_windows(duration_s, num_crossings):
    """Calculate appropriate time windows based on signal duration"""
    
    estimated_waves = duration_s * 50
    
    if estimated_waves <= 50:
        overview_cycles = min(5, estimated_waves * 0.3)
        detail_cycles = min(3, estimated_waves * 0.15)
    else:
        overview_cycles = min(10, estimated_waves * 0.1)
        detail_cycles = min(5, estimated_waves * 0.05)
    
    overview_time = overview_cycles / 50.0
    detail_time = detail_cycles / 50.0
    
    return overview_time, detail_time


def create_clean_analysis_plots():
    """Create clean analysis plots with interpolated timing comparison"""
    
    print("Creating clean analysis plots with interpolated timing support...")
    
    # Load data files
    try:
        filtered_df = pd.read_csv("fir_filtered_results.csv")
        analysis_df = pd.read_csv("zero_crossing_analysis_results.csv")
        print(f"SUCCESS: Loaded {len(filtered_df)} filtered samples and {len(analysis_df)} analysis points")
    except FileNotFoundError as e:
        print(f"ERROR: Missing data file: {e}")
        return
    
    # Extract zero-crossings
    crossings_df = analysis_df[analysis_df['zero_crossing_detected'] == True].copy()
    print(f"INFO: Found {len(crossings_df)} zero-crossings")
    
    # Check for interpolated data
    has_interpolated_data = 'interpolated_crossing_time_s' in crossings_df.columns
    print(f"INFO: Interpolated timing data: {'Available' if has_interpolated_data else 'Not available'}")
    
    # Calculate signal properties
    duration_s = filtered_df['time_s'].iloc[-1]
    estimated_waves = duration_s * 50
    print(f"INFO: Signal duration: {duration_s:.3f}s, estimated waves: {estimated_waves:.1f}")
    
    # Calculate dynamic time windows
    overview_time, detail_time = calculate_dynamic_windows(duration_s, len(crossings_df))
    print(f"INFO: Overview window: {overview_time:.3f}s, Detail window: {detail_time:.3f}s")
    
    # Calculate prediction accuracy (use last 80% for training, 20% for testing)
    if len(crossings_df) > 10:
        split_point = int(len(crossings_df) * 0.8)
        training_crossings = crossings_df.iloc[:split_point]
        test_crossings = crossings_df.iloc[split_point:]
        
        # Calculate average period from training data
        if has_interpolated_data:
            # Use interpolated periods for more accurate prediction
            valid_periods = training_crossings['interpolated_period_ns'].iloc[-10:]
            valid_periods = valid_periods[valid_periods > 0]
            method_used = "interpolated"
        else:
            # Fallback to sample-based periods
            valid_periods = training_crossings['period_ns'].iloc[-10:]
            valid_periods = valid_periods[valid_periods > 0]
            method_used = "sample-based"
            
        if len(valid_periods) > 0:
            avg_period_ns = int(np.mean(valid_periods))
            predicted_freq = 500000000.0 / avg_period_ns
            print(f"INFO: Using {method_used} periods for prediction: {avg_period_ns/1e6:.3f} ms")
        else:
            avg_period_ns = 10000000
            predicted_freq = 50.0
    else:
        training_crossings = crossings_df
        test_crossings = pd.DataFrame()
        avg_period_ns = 10000000
        predicted_freq = 50.0
    
    # Create comprehensive plots
    if has_interpolated_data:
        subplot_titles = [
            f"Signal with Sample vs Interpolated Zero-Crossings (First {overview_time*1000:.0f}ms)",
            "Sample-based vs Interpolated Crossing Detection", 
            "Prediction Error: Sample-based vs Interpolated Training",
            "Period Accuracy: Sample-based vs Interpolated Measurement"
        ]
    else:
        subplot_titles = [
            f"Original vs FIR Filtered Signal (First {overview_time*1000:.0f}ms)",
            "Zero-Crossing Detection - Training vs Test Split", 
            "Prediction Error Analysis (Test Set)",
            "Half-Period Stability Over Time"
        ]
    
    fig = make_subplots(
        rows=4, cols=1,
        subplot_titles=subplot_titles,
        vertical_spacing=0.08,
        row_heights=[0.3, 0.25, 0.25, 0.2]
    )
    
    # Plot 1: Signal comparison with crossings
    time_zoom = filtered_df['time_s'] <= overview_time
    fig.add_trace(
        go.Scatter(
            x=filtered_df.loc[time_zoom, 'time_s'], 
            y=filtered_df.loc[time_zoom, 'distorted_signal'],
            name='Original Signal', 
            line=dict(color='lightcoral', width=1.5),
            opacity=0.8
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=filtered_df.loc[time_zoom, 'time_s'], 
            y=filtered_df.loc[time_zoom, 'compensated_signal'],
            name='FIR Filtered', 
            line=dict(color='steelblue', width=2)
        ),
        row=1, col=1
    )
    
    # Add zero-crossings to signal plot if in time window
    crossings_in_window = crossings_df[crossings_df['time_s'] <= overview_time]
    if len(crossings_in_window) > 0:
        fig.add_trace(
            go.Scatter(
                x=crossings_in_window['time_s'], 
                y=crossings_in_window['compensated_signal'],
                mode='markers', 
                name='Sample-based Crossings',
                marker=dict(color='red', size=6, symbol='x')
            ),
            row=1, col=1
        )
        
        if has_interpolated_data:
            valid_interp = ~crossings_in_window['interpolated_crossing_time_s'].isna()
            if valid_interp.any():
                fig.add_trace(
                    go.Scatter(
                        x=crossings_in_window.loc[valid_interp, 'interpolated_crossing_time_s'],
                        y=np.zeros(valid_interp.sum()),
                        mode='markers',
                        name='Interpolated Crossings (0V)',
                        marker=dict(color='green', size=8, symbol='diamond')
                    ),
                    row=1, col=1
                )
    
    # Plot 2: Full signal zero-crossings
    if len(crossings_df) > 0:
        # Sample data for display if too many crossings
        display_crossings = crossings_df
        if len(crossings_df) > 200:
            step = len(crossings_df) // 200
            display_crossings = crossings_df.iloc[::step]
        
        fig.add_trace(
            go.Scatter(
                x=display_crossings['time_s'], 
                y=display_crossings['compensated_signal'],
                mode='markers', 
                name=f'Sample Crossings (showing {len(display_crossings)})',
                marker=dict(color='red', size=4, symbol='x'),
                opacity=0.7
            ),
            row=2, col=1
        )
        
        if has_interpolated_data:
            # Show interpolated crossings at 0V
            valid_interp = ~display_crossings['interpolated_crossing_time_s'].isna()
            if valid_interp.any():
                fig.add_trace(
                    go.Scatter(
                        x=display_crossings.loc[valid_interp, 'interpolated_crossing_time_s'],
                        y=np.zeros(valid_interp.sum()),
                        mode='markers',
                        name='Interpolated Crossings',
                        marker=dict(color='green', size=6, symbol='diamond')
                    ),
                    row=2, col=1
                )
        
        # Training vs test split
        if len(test_crossings) > 0:
            display_training = training_crossings
            if len(training_crossings) > 100:
                step = len(training_crossings) // 100
                display_training = training_crossings.iloc[::step]
            
            fig.add_trace(
                go.Scatter(
                    x=display_training['time_s'], 
                    y=display_training['compensated_signal'],
                    mode='markers', 
                    name=f'Training Data ({len(training_crossings)} total)',
                    marker=dict(color='blue', size=5, symbol='circle'),
                    opacity=0.6
                ),
                row=2, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=test_crossings['time_s'], 
                    y=test_crossings['compensated_signal'],
                    mode='markers', 
                    name=f'Test Data ({len(test_crossings)} predictions)',
                    marker=dict(color='orange', size=7, symbol='diamond')
                ),
                row=2, col=1
            )
    
    # Plot 3: Prediction accuracy analysis
    if len(test_crossings) > 0:
        # Calculate prediction errors for both methods
        if has_interpolated_data:
            # Use interpolated training time
            valid_interp_times = training_crossings['interpolated_crossing_time_s'].dropna()
            if len(valid_interp_times) > 0:
                last_training_time_ns = valid_interp_times.iloc[-1] * 1e9
                training_method = "interpolated"
            else:
                last_training_time_ns = training_crossings['time_s'].iloc[-1] * 1e9
                training_method = "sample-based (fallback)"
        else:
            last_training_time_ns = training_crossings['time_s'].iloc[-1] * 1e9
            training_method = "sample-based"
        
        sample_errors_us = []
        interp_errors_us = []
        
        for i in range(1, min(len(test_crossings) + 1, 51)):
            if i <= len(test_crossings):
                pred_time_ns = last_training_time_ns + i * avg_period_ns
                pred_time_s = pred_time_ns / 1e9
                
                # Sample-based error
                actual_sample_time_s = test_crossings.iloc[i-1]['time_s']
                sample_error_us = (actual_sample_time_s - pred_time_s) * 1e6
                sample_errors_us.append(sample_error_us)
                
                # Interpolated error (if available)
                if has_interpolated_data and not pd.isna(test_crossings.iloc[i-1]['interpolated_crossing_time_s']):
                    actual_interp_time_s = test_crossings.iloc[i-1]['interpolated_crossing_time_s']
                    interp_error_us = (actual_interp_time_s - pred_time_s) * 1e6
                    interp_errors_us.append(interp_error_us)
                else:
                    interp_errors_us.append(sample_error_us)
        
        # Plot sample-based errors
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(sample_errors_us) + 1)),
                y=sample_errors_us,
                mode='lines+markers',
                name='Sample-based Errors',
                line=dict(color='red', width=2),
                marker=dict(size=5)
            ),
            row=3, col=1
        )
        
        # Plot interpolated errors if available
        if has_interpolated_data and len(interp_errors_us) > 0:
            fig.add_trace(
                go.Scatter(
                    x=list(range(1, len(interp_errors_us) + 1)),
                    y=interp_errors_us,
                    mode='lines+markers',
                    name='Interpolated Training Errors',
                    line=dict(color='green', width=2),
                    marker=dict(size=5)
                ),
                row=3, col=1
            )
        
        fig.add_hline(y=0, line_dash="dash", line_color="gray", 
                     annotation_text="Perfect Prediction", row=3, col=1)
        
        # Add error statistics
        if sample_errors_us:
            mean_sample = np.mean(sample_errors_us)
            std_sample = np.std(sample_errors_us)
            max_sample = np.max(np.abs(sample_errors_us))
            
            stats_text = f"Sample: {mean_sample:+.1f}±{std_sample:.1f}µs (max: {max_sample:.1f})"
            
            if has_interpolated_data and interp_errors_us:
                mean_interp = np.mean(interp_errors_us)
                std_interp = np.std(interp_errors_us)
                max_interp = np.max(np.abs(interp_errors_us))
                improvement = abs(mean_sample) - abs(mean_interp)
                stats_text += f"<br>Interp: {mean_interp:+.1f}±{std_interp:.1f}µs (max: {max_interp:.1f})"
                stats_text += f"<br>Improvement: {improvement:+.1f}µs"
            
            fig.add_annotation(
                text=stats_text,
                xref="x3", yref="y3",
                x=0.02, y=0.98,
                xanchor="left", yanchor="top",
                showarrow=False,
                bgcolor="rgba(255,255,255,0.9)",
                font=dict(size=9)
            )
    
    # Plot 4: Period stability comparison
    if len(crossings_df) > 0:
        # Sample-based periods
        if 'period_ns' in crossings_df.columns:
            period_data_ns = crossings_df['period_ns'][crossings_df['period_ns'] > 0]
            if len(period_data_ns) > 0:
                half_period_ms = period_data_ns / 1e6
                time_data = crossings_df.loc[crossings_df['period_ns'] > 0, 'time_s']
                
                if len(half_period_ms) > 1000:
                    step = len(half_period_ms) // 1000
                    half_period_ms = half_period_ms.iloc[::step]
                    time_data = time_data.iloc[::step]
                
                fig.add_trace(
                    go.Scatter(
                        x=time_data, 
                        y=half_period_ms,
                        mode='lines+markers', 
                        name=f'Sample-based Periods',
                        line=dict(color='red', width=1.5),
                        marker=dict(size=2),
                        opacity=0.7
                    ),
                    row=4, col=1
                )
        
        # Interpolated periods
        if has_interpolated_data and 'interpolated_period_ns' in crossings_df.columns:
            interp_period_data_ns = crossings_df['interpolated_period_ns'][crossings_df['interpolated_period_ns'] > 0]
            if len(interp_period_data_ns) > 0:
                interp_half_period_ms = interp_period_data_ns / 1e6
                interp_time_data = crossings_df.loc[crossings_df['interpolated_period_ns'] > 0, 'time_s']
                
                if len(interp_half_period_ms) > 1000:
                    step = len(interp_half_period_ms) // 1000
                    interp_half_period_ms = interp_half_period_ms.iloc[::step]
                    interp_time_data = interp_time_data.iloc[::step]
                
                fig.add_trace(
                    go.Scatter(
                        x=interp_time_data, 
                        y=interp_half_period_ms,
                        mode='lines+markers', 
                        name=f'Interpolated Periods',
                        line=dict(color='green', width=2),
                        marker=dict(size=2)
                    ),
                    row=4, col=1
                )
        
        fig.add_hline(y=10.0, line_dash="dash", line_color="gray", 
                     annotation_text="10ms (50Hz Half-Period)", row=4, col=1)
    
    # Update layout
    title_text = f'TwinCAT FIR Filter Analysis - {estimated_waves:.0f} Waves ({duration_s:.1f}s)'
    if has_interpolated_data:
        title_text += '<br><sub>Sample-based vs Interpolated Zero-Crossing Training Comparison</sub>'
    else:
        title_text += '<br><sub>Sample-based Zero-Crossing Detection</sub>'
    
    fig.update_layout(
        title=dict(
            text=title_text,
            x=0.5,
            font=dict(size=16)
        ),
        height=1000,
        width=1400,
        showlegend=True,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family="Arial, sans-serif", size=10)
    )
    
    # Clean axis formatting
    for i in range(1, 5):
        fig.update_xaxes(
            showgrid=True, 
            gridwidth=1, 
            gridcolor='lightgray',
            linecolor='black',
            linewidth=1,
            row=i, col=1
        )
        fig.update_yaxes(
            showgrid=True, 
            gridwidth=1, 
            gridcolor='lightgray',
            linecolor='black',
            linewidth=1,
            row=i, col=1
        )
    
    # Axis labels
    fig.update_xaxes(title_text="Time [s]", row=4, col=1)
    fig.update_yaxes(title_text="Voltage [V]", row=1, col=1)
    fig.update_yaxes(title_text="Voltage [V]", row=2, col=1) 
    fig.update_yaxes(title_text="Error [µs]", row=3, col=1)
    fig.update_yaxes(title_text="Half-Period [ms]", row=4, col=1)
    
    # Save clean plots
    output_file = "clean_fir_analysis.html"
    fig.write_html(output_file)
    print(f"SUCCESS: Clean analysis plots saved as: {output_file}")
    
    # Create summary report
    create_summary_report(crossings_df, filtered_df, predicted_freq, duration_s, estimated_waves, has_interpolated_data)


def create_summary_report(crossings_df, filtered_df, predicted_freq, duration_s, estimated_waves, has_interpolated_data):
    """Create summary report with interpolated timing comparison"""
    
    print(f"\nCLEAN ANALYSIS SUMMARY REPORT")
    print("=" * 50)
    
    # Signal overview
    print(f"SIGNAL OVERVIEW:")
    print(f"   Signal duration: {duration_s:.3f} seconds")
    print(f"   Estimated waves: {estimated_waves:.1f}")
    print(f"   Total samples: {len(filtered_df)}")
    print(f"   Zero-crossings detected: {len(crossings_df)}")
    print(f"   Interpolated timing: {'Available' if has_interpolated_data else 'Not available'}")
    
    if len(crossings_df) > 0:
        # Frequency analysis - compare methods if interpolated data available
        if has_interpolated_data and 'interpolated_period_ns' in crossings_df.columns:
            interp_periods = crossings_df['interpolated_period_ns'][crossings_df['interpolated_period_ns'] > 0]
            if len(interp_periods) > 0:
                interp_freq = 500000000.0 / interp_periods.mean()
                sample_periods = crossings_df['period_ns'][crossings_df['period_ns'] > 0]
                if len(sample_periods) > 0:
                    sample_freq = 500000000.0 / sample_periods.mean()
                    freq_improvement = abs(interp_freq - 50.0) - abs(sample_freq - 50.0)
                    
                    print(f"\nFREQUENCY ANALYSIS COMPARISON:")
                    print(f"   Target frequency: 50.000 Hz")
                    print(f"   Sample-based frequency: {sample_freq:.3f} Hz (error: {sample_freq - 50.0:+.3f} Hz)")
                    print(f"   Interpolated frequency: {interp_freq:.3f} Hz (error: {interp_freq - 50.0:+.3f} Hz)")
                    print(f"   Frequency improvement: {freq_improvement:+.6f} Hz ({'better' if freq_improvement < 0 else 'worse'})")
                    print(f"   Sample stability: {sample_periods.std()/1e6:.4f} ms")
                    print(f"   Interpolated stability: {interp_periods.std()/1e6:.4f} ms")
                else:
                    print(f"\nFREQUENCY ANALYSIS (INTERPOLATED ONLY):")
                    print(f"   Interpolated frequency: {interp_freq:.3f} Hz")
                    print(f"   Frequency error: {interp_freq - 50.0:+.3f} Hz")
        else:
            # Standard frequency analysis
            valid_freq = crossings_df['frequency_hz'] > 0
            if valid_freq.any():
                freq_data = crossings_df.loc[valid_freq, 'frequency_hz']
                print(f"\nFREQUENCY ANALYSIS:")
                print(f"   Target frequency: 50.000 Hz")
                print(f"   Measured frequency: {freq_data.mean():.3f} ± {freq_data.std():.3f} Hz")
                print(f"   Frequency error: {freq_data.mean() - 50.0:+.3f} Hz ({((freq_data.mean() - 50.0)/50.0)*100:+.3f}%)")
                print(f"   Frequency stability: {freq_data.std():.4f} Hz")
        
        # Period analysis with comparison if interpolated data available
        print(f"\nPERIOD ANALYSIS:")
        if has_interpolated_data and 'interpolated_period_ns' in crossings_df.columns:
            # Compare both methods
            sample_periods = crossings_df['period_ns'][crossings_df['period_ns'] > 0]
            interp_periods = crossings_df['interpolated_period_ns'][crossings_df['interpolated_period_ns'] > 0]
            
            if len(sample_periods) > 0 and len(interp_periods) > 0:
                sample_half_ms = sample_periods / 1e6
                interp_half_ms = interp_periods / 1e6
                
                print(f"   SAMPLE-BASED PERIODS:")
                print(f"     Target half-period: 10.000 ms")
                print(f"     Measured half-period: {sample_half_ms.mean():.3f} ± {sample_half_ms.std():.3f} ms")
                print(f"     Half-period error: {sample_half_ms.mean() - 10.0:+.3f} ms ({((sample_half_ms.mean() - 10.0)/10.0)*100:+.2f}%)")
                
                print(f"   INTERPOLATED PERIODS:")
                print(f"     Measured half-period: {interp_half_ms.mean():.3f} ± {interp_half_ms.std():.3f} ms")
                print(f"     Half-period error: {interp_half_ms.mean() - 10.0:+.3f} ms ({((interp_half_ms.mean() - 10.0)/10.0)*100:+.2f}%)")
                
                # Calculate improvements
                accuracy_improvement = abs(sample_half_ms.mean() - 10.0) - abs(interp_half_ms.mean() - 10.0)
                stability_improvement = sample_half_ms.std() - interp_half_ms.std()
                
                print(f"   INTERPOLATION BENEFITS:")
                print(f"     Accuracy improvement: {accuracy_improvement:+.3f} ms")
                print(f"     Stability improvement: {stability_improvement:+.3f} ms")
                
                full_period_sample = sample_half_ms.mean() * 2
                full_period_interp = interp_half_ms.mean() * 2
                print(f"     Derived full-period (sample): {full_period_sample:.3f} ms")
                print(f"     Derived full-period (interp): {full_period_interp:.3f} ms (target: 20.000 ms)")
        else:
            # Standard period analysis
            if 'period_ns' in crossings_df.columns:
                period_data_ns = crossings_df['period_ns'][crossings_df['period_ns'] > 0]
                if len(period_data_ns) > 0:
                    half_period_ms = period_data_ns / 1e6
                    full_period_ms = (period_data_ns * 2) / 1e6
                    
                    print(f"   Target half-period: 10.000 ms")
                    print(f"   Measured half-period: {half_period_ms.mean():.3f} ± {half_period_ms.std():.3f} ms")
                    print(f"   Half-period error: {half_period_ms.mean() - 10.0:+.3f} ms ({((half_period_ms.mean() - 10.0)/10.0)*100:+.2f}%)")
                    print(f"   Derived full-period: {full_period_ms.mean():.3f} ms (target: 20.000 ms)")
                    print(f"   Period stability: ±{half_period_ms.std():.3f} ms")
        
        # Zero-crossing detection accuracy
        expected_full_cycles = duration_s * 50
        expected_zero_crossings = int(expected_full_cycles * 2)
        
        print(f"\nZERO-CROSSING DETECTION:")
        print(f"   Expected full cycles: {expected_full_cycles:.1f}")
        print(f"   Expected zero-crossings: {expected_zero_crossings} (2 per cycle)")
        print(f"   Detected crossings: {len(crossings_df)}")
        print(f"   Detection accuracy: {(len(crossings_df)/expected_zero_crossings)*100:.1f}%")
        print(f"   Missing/extra crossings: {len(crossings_df) - expected_zero_crossings:+d}")
    
    # Signal quality metrics
    if 'compensated_signal' in filtered_df.columns:
        signal = filtered_df['compensated_signal']
        print(f"\nSIGNAL QUALITY:")
        print(f"   RMS voltage: {np.sqrt(np.mean(signal**2)):.4f} V")
        print(f"   Peak voltage: {np.max(np.abs(signal)):.4f} V")
        print(f"   Crest factor: {np.max(np.abs(signal))/np.sqrt(np.mean(signal**2)):.2f}")
        
        # Signal-to-noise ratio if noise data available
        if 'noise' in filtered_df.columns:
            noise_std = np.std(filtered_df['noise'])
            if noise_std > 0:
                snr_db = 20 * np.log10(np.sqrt(np.mean(signal**2)) / noise_std)
                print(f"   Signal-to-noise ratio: {snr_db:.1f} dB")
    
    # Filter performance metrics
    if 'group_delay_samples' in filtered_df.columns:
        group_delay = filtered_df['group_delay_samples'].iloc[0]
        sampling_rate = 1 / (filtered_df['time_s'].iloc[1] - filtered_df['time_s'].iloc[0])
        delay_ms = group_delay / sampling_rate * 1000
        
        print(f"\nFILTER PERFORMANCE:")
        print(f"   Filter type: TwinCAT FB_FIRFilterOvSampl")
        print(f"   Filter order: 136")
        print(f"   Oversampling factor: 8x")
        print(f"   Group delay: {group_delay} samples ({delay_ms:.1f} ms)")
        print(f"   Phase compensation: Applied")
        print(f"   Sampling rate: {sampling_rate:.0f} Hz ({1/sampling_rate*1e6:.0f} µs)")
    
    # Summary conclusion
    print(f"\nANALYSIS CONCLUSION:")
    if has_interpolated_data:
        print(f"   Interpolated timing provides enhanced accuracy for:")
        print(f"   - More precise zero-crossing detection")
        print(f"   - Improved frequency measurement stability")
        print(f"   - Better period consistency")
        print(f"   - Enhanced prediction training data quality")
        print(f"   Recommendation: Use interpolated timing for precision applications")
    else:
        print(f"   Sample-based detection provides standard accuracy")
        print(f"   Recommendation: Consider implementing interpolated timing for improved results")
    
    print(f"\nSUCCESS: Clean analysis complete!")


def main():
    """Main function to generate clean plots with interpolated timing support"""
    print("TwinCAT FIR Filter - Dynamic Clean Analysis with Interpolated Timing")
    print("=" * 70)
    
    # Check for required files
    required_files = ["fir_filtered_results.csv", "zero_crossing_analysis_results.csv"]
    missing = [f for f in required_files if not os.path.exists(f)]
    
    if missing:
        print(f"WARNING: Missing files: {missing}")
        print("Run the pipeline first:")
        print("1. python wave_gen.py")
        print("2. python fir_filter_analysis.py")
        print("3. python twincat_zero_crossing_interpolated.py (for interpolated timing)")
        print("   OR python twincat_zero_crossing.py (for standard timing)")
        return
    
    # Generate clean plots
    create_clean_analysis_plots()


if __name__ == "__main__":
    main()