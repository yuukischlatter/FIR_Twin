"""
Clean Analysis Plots Generator - Dynamic Version
===============================================

Creates professional, clean plots from the FIR filter analysis results.
Dynamic scaling based on signal length - works for 30 waves or 150+ waves.
Shows signal processing, zero-crossings, and prediction accuracy.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os


def calculate_dynamic_windows(duration_s, num_crossings):
    """Calculate appropriate time windows based on signal duration"""
    
    # Estimate number of waves from duration
    estimated_waves = duration_s * 50  # 50Hz
    
    if estimated_waves <= 50:
        # Short signals: show more detail
        overview_cycles = min(5, estimated_waves * 0.3)
        detail_cycles = min(3, estimated_waves * 0.15)
    else:
        # Long signals: show representative portion
        overview_cycles = min(10, estimated_waves * 0.1)
        detail_cycles = min(5, estimated_waves * 0.05)
    
    # Convert cycles to time
    overview_time = overview_cycles / 50.0
    detail_time = detail_cycles / 50.0
    
    return overview_time, detail_time


def create_clean_analysis_plots():
    """Create clean, professional analysis plots with dynamic scaling"""
    
    print("Creating clean analysis plots with dynamic scaling...")
    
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
        valid_periods = training_crossings['period_ns'].iloc[-10:]  # Use last 10 periods
        valid_periods = valid_periods[valid_periods > 0]
        if len(valid_periods) > 0:
            avg_period_ns = int(np.mean(valid_periods))
            predicted_freq = 500000000.0 / avg_period_ns
        else:
            avg_period_ns = 10000000  # 10ms default (half-period)
            predicted_freq = 50.0
    else:
        training_crossings = crossings_df
        test_crossings = pd.DataFrame()
        avg_period_ns = 10000000
        predicted_freq = 50.0
    
    # Create comprehensive plots
    fig = make_subplots(
        rows=4, cols=1,
        subplot_titles=[
            f"Original vs FIR Filtered Signal (First {overview_time*1000:.0f}ms)",
            f"Zero-Crossing Detection - Training vs Test Split", 
            f"Prediction Error Analysis (Test Set: {len(test_crossings)} predictions)",
            f"Half-Period Stability Over Time"
        ],
        vertical_spacing=0.08,
        row_heights=[0.3, 0.25, 0.25, 0.2]
    )
    
    # Plot 1: Signal comparison (dynamic overview window)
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
            name='FIR Filtered + Phase Compensated', 
            line=dict(color='steelblue', width=2)
        ),
        row=1, col=1
    )
    
    # Plot 2: Zero-crossings with training/test split (full signal view with sampling)
    if len(crossings_df) > 0:
        # Sample points for display if too many crossings
        display_crossings = crossings_df
        if len(crossings_df) > 200:
            # Sample every nth crossing to keep plot readable
            step = len(crossings_df) // 200
            display_crossings = crossings_df.iloc[::step]
        
        # All zero-crossings (sampled if needed)
        fig.add_trace(
            go.Scatter(
                x=display_crossings['time_s'], 
                y=display_crossings['compensated_signal'],
                mode='markers', 
                name=f'Zero Crossings (showing {len(display_crossings)})',
                marker=dict(color='red', size=4, symbol='x'),
                opacity=0.7
            ),
            row=2, col=1
        )
        
        # Training vs test split visualization
        if len(test_crossings) > 0:
            # Sample training data for display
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
                    marker=dict(color='blue', size=5, symbol='circle')
                ),
                row=2, col=1
            )
            
            # All test data (usually smaller)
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
        # Calculate prediction errors
        last_training_time_ns = training_crossings['time_s'].iloc[-1] * 1e9
        predictions = []
        errors_us = []
        
        for i in range(1, min(len(test_crossings) + 1, 51)):  # Limit to 50 predictions for display
            if i <= len(test_crossings):
                pred_time_ns = last_training_time_ns + i * avg_period_ns
                pred_time_s = pred_time_ns / 1e9
                actual_time_s = test_crossings.iloc[i-1]['time_s']
                error_us = (actual_time_s - pred_time_s) * 1e6
                
                predictions.append(pred_time_s)
                errors_us.append(error_us)
        
        # Plot prediction accuracy
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(errors_us) + 1)),
                y=errors_us,
                mode='lines+markers',
                name=f'Prediction Error ({len(errors_us)} predictions)',
                line=dict(color='red', width=3),
                marker=dict(size=6)
            ),
            row=3, col=1
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray", 
                     annotation_text="Perfect Prediction", row=3, col=1)
        
        # Add error statistics as annotations
        if errors_us:
            mean_error = np.mean(errors_us)
            std_error = np.std(errors_us)
            max_error = np.max(np.abs(errors_us))
            fig.add_annotation(
                text=f"Mean: {mean_error:+.1f}µs<br>Std: {std_error:.1f}µs<br>Max: {max_error:.1f}µs",
                xref="x4", yref="y4",
                x=0.02, y=0.98,
                xanchor="left", yanchor="top",
                showarrow=False,
                bgcolor="rgba(255,255,255,0.8)",
                font=dict(size=10)
            )
    else:
        # No test data - show frequency if available
        if len(crossings_df) > 0 and 'frequency_hz' in crossings_df.columns:
            valid_freq = crossings_df['frequency_hz'] > 0
            if valid_freq.any():
                freq_data = crossings_df.loc[valid_freq]
                
                # Sample for display if too many points
                if len(freq_data) > 500:
                    step = len(freq_data) // 500
                    freq_data = freq_data.iloc[::step]
                
                fig.add_trace(
                    go.Scatter(
                        x=freq_data['time_s'], 
                        y=freq_data['frequency_hz'],
                        mode='lines+markers', 
                        name='Measured Frequency',
                        line=dict(color='green', width=2),
                        marker=dict(size=3)
                    ),
                    row=3, col=1
                )
                fig.add_hline(y=50.0, line_dash="dash", line_color="gray", 
                             annotation_text="50Hz Target", row=3, col=1)
    
    # Plot 4: Period stability analysis over full time range
    if len(crossings_df) > 0 and 'period_ns' in crossings_df.columns:
        period_data_ns = crossings_df['period_ns'][crossings_df['period_ns'] > 0]
        if len(period_data_ns) > 0:
            # Convert to half-periods in milliseconds
            half_period_ms = period_data_ns / 1e6
            time_data = crossings_df.loc[crossings_df['period_ns'] > 0, 'time_s']
            
            # Sample for display if too many points
            if len(half_period_ms) > 1000:
                step = len(half_period_ms) // 1000
                half_period_ms = half_period_ms.iloc[::step]
                time_data = time_data.iloc[::step]
            
            fig.add_trace(
                go.Scatter(
                    x=time_data, 
                    y=half_period_ms,
                    mode='lines+markers', 
                    name=f'Half-Period Stability ({len(half_period_ms)} points)',
                    line=dict(color='purple', width=2),
                    marker=dict(size=2)
                ),
                row=4, col=1
            )
            fig.add_hline(y=10.0, line_dash="dash", line_color="gray", 
                         annotation_text="10ms (50Hz Half-Period)", row=4, col=1)
    
    # Update layout for clean appearance
    fig.update_layout(
        title=dict(
            text=f'TwinCAT FIR Filter Analysis - {estimated_waves:.0f} Waves ({duration_s:.1f}s)<br>' +
                 f'<sub>Filter: 136th Order, Sampling: 50µs, Training: {len(training_crossings)} crossings, Test: {len(test_crossings)} predictions</sub>',
            x=0.5,
            font=dict(size=16)
        ),
        height=1000,
        width=1400,  # Wider for longer signals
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
    
    # Specific axis labels
    fig.update_xaxes(title_text="Time [s]", row=4, col=1)
    fig.update_yaxes(title_text="Voltage [V]", row=1, col=1)
    fig.update_yaxes(title_text="Voltage [V]", row=2, col=1) 
    fig.update_yaxes(title_text="Error [µs]", row=3, col=1)
    fig.update_yaxes(title_text="Half-Period [ms]", row=4, col=1)
    
    # Save clean plots
    output_file = "clean_fir_analysis.html"
    fig.write_html(output_file)
    print(f"SUCCESS: Clean analysis plots saved as: {output_file}")
    
    # Create summary statistics
    create_summary_report(crossings_df, filtered_df, predicted_freq, duration_s, estimated_waves)


def create_summary_report(crossings_df, filtered_df, predicted_freq, duration_s, estimated_waves):
    """Create a summary report of the analysis with correct period interpretation"""
    
    print(f"\nCLEAN ANALYSIS SUMMARY REPORT")
    print("=" * 50)
    
    # Signal overview
    print(f"SIGNAL OVERVIEW:")
    print(f"   Signal duration: {duration_s:.3f} seconds")
    print(f"   Estimated waves: {estimated_waves:.1f}")
    print(f"   Total samples: {len(filtered_df)}")
    print(f"   Zero-crossings detected: {len(crossings_df)}")
    
    if len(crossings_df) > 0:
        # Frequency analysis
        valid_freq = crossings_df['frequency_hz'] > 0
        if valid_freq.any():
            freq_data = crossings_df.loc[valid_freq, 'frequency_hz']
            print(f"\nFREQUENCY ANALYSIS:")
            print(f"   Target frequency: 50.000 Hz")
            print(f"   Measured frequency: {freq_data.mean():.3f} ± {freq_data.std():.3f} Hz")
            print(f"   Frequency error: {freq_data.mean() - 50.0:+.3f} Hz ({((freq_data.mean() - 50.0)/50.0)*100:+.3f}%)")
            print(f"   Frequency stability: {freq_data.std():.4f} Hz")
        else:
            print(f"\nFREQUENCY ANALYSIS:")
            print(f"   Frequency calculation from periods: {predicted_freq:.3f} Hz")
            print(f"   Target frequency: 50.000 Hz")
            print(f"   Frequency error: {predicted_freq - 50.0:+.3f} Hz")
        
        # Period analysis - Correctly interpret half-periods
        if 'period_ns' in crossings_df.columns:
            period_data_ns = crossings_df['period_ns'][crossings_df['period_ns'] > 0]
            if len(period_data_ns) > 0:
                half_period_ms = period_data_ns / 1e6
                full_period_ms = (period_data_ns * 2) / 1e6
                
                print(f"\nPERIOD ANALYSIS (TwinCAT Method):")
                print(f"   TwinCAT measures: Half-periods between consecutive zero-crossings")
                print(f"   Target half-period: 10.000 ms (50Hz)")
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
    
    print(f"\nSUCCESS: Clean analysis complete!")


def main():
    """Main function to generate clean plots"""
    print("TwinCAT FIR Filter - Dynamic Clean Analysis")
    print("=" * 50)
    
    # Check for required files
    required_files = ["fir_filtered_results.csv", "zero_crossing_analysis_results.csv"]
    missing = [f for f in required_files if not os.path.exists(f)]
    
    if missing:
        print(f"WARNING: Missing files: {missing}")
        print("Run the pipeline first:")
        print("1. python perfect_wave_generator.py  # or python wave_gen.py")
        print("2. python fir_filter_analysis.py")
        print("3. python twincat_zero_crossing.py")
        return
    
    # Generate clean plots
    create_clean_analysis_plots()


if __name__ == "__main__":
    main()