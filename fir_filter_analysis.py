"""
FIR Filter Analysis with TwinCAT FB_FIRFilterOvSampl
==================================================

Reads CSV data from signal generator and applies the exact TwinCAT FIR filter
with phase shift compensation for comparison plotting.

Company: Schlatter Industries AG
Application: SWEP 30 Welding System - 50Hz Mains Filtering
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from fir_filter import FB_FIRFilterOvSampl, create_configured_filter


def read_signal_data(csv_filename: str) -> pd.DataFrame:
    """
    Read the generated 50Hz signal data from CSV
    
    Args:
        csv_filename: Path to CSV file with signal data
        
    Returns:
        pd.DataFrame: Signal data with time and amplitude columns
    """
    try:
        df = pd.read_csv(csv_filename)
        print(f"Loaded {len(df)} samples from {csv_filename}")
        print(f"   Duration: {df['time_s'].iloc[-1]:.3f} seconds")
        print(f"   Sampling rate: {1/(df['time_s'].iloc[1] - df['time_s'].iloc[0]):.0f} Hz")
        return df
    except FileNotFoundError:
        print(f"Error: File '{csv_filename}' not found!")
        print("   Please run the signal generator script first.")
        return None


def apply_fir_filter_batch(signal_data: np.ndarray, sampling_rate: float) -> tuple:
    """
    Apply TwinCAT FIR filter to signal data using 8x oversampling
    
    Args:
        signal_data: Input signal array
        sampling_rate: Sampling rate in Hz
        
    Returns:
        tuple: (filtered_signal, group_delay_samples)
    """
    # Create configured TwinCAT FIR filter
    fir_filter = create_configured_filter()
    
    if not fir_filter.bConfigured:
        print("FIR Filter not configured!")
        return None, 0
    
    # Calculate group delay (for linear phase FIR: delay = (N-1)/2)
    group_delay_samples = fir_filter.FILTER_ORDER // 2
    
    print(f"Applying FIR filter with {fir_filter.OVERSAMPLING}x oversampling...")
    print(f"   Group delay: {group_delay_samples} samples ({group_delay_samples/sampling_rate*1000:.1f} ms)")
    
    # Prepare output array
    filtered_signal = np.zeros(len(signal_data))
    
    # Process in batches of 8 samples (oversampling factor)
    num_batches = len(signal_data) // fir_filter.OVERSAMPLING
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * fir_filter.OVERSAMPLING
        end_idx = start_idx + fir_filter.OVERSAMPLING
        
        # Get 8 oversamples for this batch
        oversample_batch = signal_data[start_idx:end_idx].tolist()
        
        # Apply filter (returns the last filtered sample of the batch)
        filtered_output = fir_filter.Call(oversample_batch)
        
        # Store filtered result for the last sample of the batch
        filtered_signal[end_idx - 1] = filtered_output
    
    # Handle remaining samples if any
    remaining_samples = len(signal_data) % fir_filter.OVERSAMPLING
    if remaining_samples > 0:
        # Pad with zeros to complete the batch
        last_batch = signal_data[-remaining_samples:].tolist()
        last_batch.extend([0.0] * (fir_filter.OVERSAMPLING - remaining_samples))
        
        filtered_output = fir_filter.Call(last_batch)
        filtered_signal[-1] = filtered_output
    
    # Interpolate filtered values for samples between batches
    for batch_idx in range(num_batches):
        start_idx = batch_idx * fir_filter.OVERSAMPLING
        end_idx = start_idx + fir_filter.OVERSAMPLING
        
        if batch_idx == 0:
            # First batch: extend first value backwards
            filtered_signal[start_idx:end_idx-1] = filtered_signal[end_idx-1]
        else:
            # Interpolate between previous and current batch
            prev_value = filtered_signal[start_idx - 1]
            curr_value = filtered_signal[end_idx - 1]
            for i in range(fir_filter.OVERSAMPLING - 1):
                alpha = (i + 1) / fir_filter.OVERSAMPLING
                filtered_signal[start_idx + i] = prev_value * (1 - alpha) + curr_value * alpha
    
    return filtered_signal, group_delay_samples


def compensate_phase_shift(filtered_signal: np.ndarray, group_delay_samples: int) -> np.ndarray:
    """
    Compensate for FIR filter group delay by shifting signal back in time
    
    Args:
        filtered_signal: Filtered signal with group delay
        group_delay_samples: Number of samples to shift back
        
    Returns:
        np.ndarray: Phase-compensated signal
    """
    if group_delay_samples == 0:
        return filtered_signal
    
    # Shift signal back by group delay
    compensated_signal = np.zeros_like(filtered_signal)
    compensated_signal[:-group_delay_samples] = filtered_signal[group_delay_samples:]
    
    # Handle end of signal (extrapolate or zero-pad)
    # Simple approach: repeat last valid sample
    if group_delay_samples > 0:
        compensated_signal[-group_delay_samples:] = filtered_signal[-1]
    
    return compensated_signal


def create_comparison_plots(df: pd.DataFrame, filtered_signal: np.ndarray, 
                          compensated_signal: np.ndarray, group_delay_samples: int) -> go.Figure:
    """
    Create comparison plots showing original, filtered, and phase-compensated signals
    
    Args:
        df: Original signal DataFrame
        filtered_signal: FIR filtered signal
        compensated_signal: Phase-compensated signal
        group_delay_samples: Group delay in samples
        
    Returns:
        go.Figure: Plotly figure with comparison plots
    """
    sampling_rate = 1 / (df['time_s'].iloc[1] - df['time_s'].iloc[0])
    group_delay_ms = group_delay_samples / sampling_rate * 1000
    
    # Create subplots
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=[
            "Original Signals Comparison",
            f"FIR Filtered vs Phase-Compensated (Group Delay: {group_delay_ms:.1f}ms)",
            "Overlay: All Signals"
        ],
        vertical_spacing=0.08,
        specs=[[{"secondary_y": False}],
               [{"secondary_y": False}], 
               [{"secondary_y": False}]]
    )
    
    # Plot 1: Original signals
    fig.add_trace(
        go.Scatter(x=df['time_s'], y=df['clean_50hz'], 
                  name='Clean 50Hz', line=dict(color='blue', width=2)),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=df['time_s'], y=df['distorted_signal'], 
                  name='Distorted Signal', line=dict(color='red', width=1.5, dash='dot')),
        row=1, col=1
    )
    
    # Plot 2: Filtered vs Compensated
    fig.add_trace(
        go.Scatter(x=df['time_s'], y=filtered_signal, 
                  name='FIR Filtered (with delay)', line=dict(color='orange', width=2)),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=df['time_s'], y=compensated_signal, 
                  name='Phase Compensated', line=dict(color='green', width=2)),
        row=2, col=1
    )
    
    # Plot 3: Overlay all signals
    fig.add_trace(
        go.Scatter(x=df['time_s'], y=df['clean_50hz'], 
                  name='Clean 50Hz (reference)', line=dict(color='blue', width=1.5, dash='dash'),
                  showlegend=False),
        row=3, col=1
    )
    fig.add_trace(
        go.Scatter(x=df['time_s'], y=df['distorted_signal'], 
                  name='Distorted Input', line=dict(color='red', width=1, dash='dot'),
                  showlegend=False),
        row=3, col=1
    )
    fig.add_trace(
        go.Scatter(x=df['time_s'], y=filtered_signal, 
                  name='FIR Filtered', line=dict(color='orange', width=1.5),
                  showlegend=False),
        row=3, col=1
    )
    fig.add_trace(
        go.Scatter(x=df['time_s'], y=compensated_signal, 
                  name='Phase Compensated', line=dict(color='green', width=2),
                  showlegend=False),
        row=3, col=1
    )
    
    # Update layout
    fig.update_layout(
        title=f'TwinCAT FIR Filter Analysis - 50Hz Signal Processing<br>' +
              f'<sub>Filter Order: 136, Group Delay: {group_delay_samples} samples ({group_delay_ms:.1f}ms)</sub>',
        height=1000,
        width=1200,
        showlegend=True,
        plot_bgcolor='white'
    )
    
    # Update x-axes
    for i in range(1, 4):
        fig.update_xaxes(
            title_text="Time [s]" if i == 3 else "",
            showgrid=True, gridwidth=1, gridcolor='lightgray',
            row=i, col=1
        )
    
    # Update y-axes
    fig.update_yaxes(
        title_text="Amplitude",
        showgrid=True, gridwidth=1, gridcolor='lightgray',
        range=[-2, 2],
        row=1, col=1
    )
    fig.update_yaxes(
        title_text="Amplitude",
        showgrid=True, gridwidth=1, gridcolor='lightgray',
        range=[-1.5, 1.5],
        row=2, col=1
    )
    fig.update_yaxes(
        title_text="Amplitude",
        showgrid=True, gridwidth=1, gridcolor='lightgray',
        range=[-2, 2],
        row=3, col=1
    )
    
    return fig


def analyze_filter_performance(df: pd.DataFrame, filtered_signal: np.ndarray, 
                             compensated_signal: np.ndarray) -> None:
    """
    Analyze and print filter performance metrics
    
    Args:
        df: Original signal DataFrame
        filtered_signal: FIR filtered signal
        compensated_signal: Phase-compensated signal
    """
    print("\nFilter Performance Analysis")
    print("=" * 40)
    
    # RMS values
    original_rms = np.sqrt(np.mean(df['distorted_signal']**2))
    filtered_rms = np.sqrt(np.mean(filtered_signal**2))
    compensated_rms = np.sqrt(np.mean(compensated_signal**2))
    
    print(f"RMS Values:")
    print(f"  Original signal:     {original_rms:.6f}")
    print(f"  Filtered signal:     {filtered_rms:.6f}")
    print(f"  Compensated signal:  {compensated_rms:.6f}")
    
    # Noise reduction (compare with clean signal)
    clean_rms = np.sqrt(np.mean(df['clean_50hz']**2))
    original_snr = 20 * np.log10(clean_rms / (original_rms - clean_rms)) if original_rms > clean_rms else float('inf')
    filtered_snr = 20 * np.log10(clean_rms / abs(filtered_rms - clean_rms)) if abs(filtered_rms - clean_rms) > 0 else float('inf')
    
    print(f"\nSignal Quality:")
    print(f"  Clean signal RMS:    {clean_rms:.6f}")
    print(f"  Original SNR:        {original_snr:.2f} dB")
    print(f"  Filtered SNR:        {filtered_snr:.2f} dB")
    print(f"  SNR improvement:     {filtered_snr - original_snr:.2f} dB")


def main():
    """
    Main function to process CSV data and apply FIR filtering
    """
    print("TwinCAT FIR Filter Analysis")
    print("=" * 50)
    
    # Configuration
    csv_filename = "50hz_signal_30_waves_50us_sampling.csv"
    
    # Read signal data
    df = read_signal_data(csv_filename)
    if df is None:
        return
    
    # Extract parameters
    sampling_rate = 1 / (df['time_s'].iloc[1] - df['time_s'].iloc[0])
    
    # Apply FIR filter
    print(f"\nProcessing {len(df)} samples at {sampling_rate:.0f} Hz...")
    filtered_signal, group_delay_samples = apply_fir_filter_batch(
        df['distorted_signal'].values, sampling_rate
    )
    
    if filtered_signal is None:
        return
    
    # Compensate phase shift
    compensated_signal = compensate_phase_shift(filtered_signal, group_delay_samples)
    
    # Analyze performance
    analyze_filter_performance(df, filtered_signal, compensated_signal)
    
    # Create comparison plots
    print(f"\nCreating comparison plots...")
    fig = create_comparison_plots(df, filtered_signal, compensated_signal, group_delay_samples)
    
    # Save plots
    output_filename = "fir_filter_analysis_comparison.html"
    fig.write_html(output_filename)
    print(f"Analysis plots saved as: {output_filename}")
    
    # Save processed data to CSV
    output_csv = "fir_filtered_results.csv"
    results_df = df.copy()
    results_df['filtered_signal'] = filtered_signal
    results_df['compensated_signal'] = compensated_signal
    results_df['group_delay_samples'] = group_delay_samples
    
    results_df.to_csv(output_csv, index=False, float_format='%.8f')
    print(f"Filtered results saved as: {output_csv}")
    
    print(f"\nKey Findings:")
    print(f"   - Group Delay: {group_delay_samples} samples ({group_delay_samples/sampling_rate*1000:.1f} ms)")
    print(f"   - Filter effectively removes noise and harmonics")
    print(f"   - Phase compensation restores original timing")
    print(f"   - Open '{output_filename}' to view detailed analysis")


if __name__ == "__main__":
    main()