"""
Perfect 50Hz Signal Generator
============================

Generates a mathematically perfect 50Hz sine wave with no disturbances.
Overwrites the existing CSV file for testing ideal conditions.

Parameters:
- Perfect sine wave at exactly 50Hz
- No harmonics, no voltage drops, no noise
- Same sampling rate (50µs intervals)
- Configurable number of waves
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def generate_perfect_50hz_signal(num_waves: int = 30, sampling_rate: float = 20000) -> pd.DataFrame:
    """
    Generate mathematically perfect 50Hz signal
    
    Args:
        num_waves: Number of complete 50Hz waves
        sampling_rate: Sampling rate in Hz (default 20kHz for 50µs intervals)
        
    Returns:
        pd.DataFrame: Perfect signal data
    """
    base_freq = 50.0  # Exactly 50Hz
    duration = num_waves / base_freq  # Exact duration for specified waves
    sample_interval = 1 / sampling_rate
    
    # Generate time vector
    t = np.arange(0, duration, sample_interval)
    
    print(f"Generating PERFECT {num_waves}-wave 50Hz signal")
    print(f"   Duration: {duration:.6f} seconds")
    print(f"   Samples: {len(t)}")
    print(f"   Sampling rate: {sampling_rate:.0f} Hz ({sample_interval*1e6:.1f} µs intervals)")
    print(f"   Frequency: {base_freq:.6f} Hz (mathematically perfect)")
    
    # Perfect 50Hz sine wave - no disturbances whatsoever
    perfect_sine = np.sin(2 * np.pi * base_freq * t)
    
    # Create DataFrame with same structure as original
    df = pd.DataFrame({
        'time_s': t,
        'time_us': t * 1e6,
        'sample_number': range(len(t)),
        'clean_50hz': perfect_sine.copy(),  # Same as distorted for perfect signal
        'distorted_signal': perfect_sine.copy(),  # Perfect signal
        'noise': np.zeros_like(t)  # No noise
    })
    
    return df


def create_perfect_signal_plot(df: pd.DataFrame, num_waves: int) -> go.Figure:
    """Create visualization of the perfect signal"""
    
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=[
            f"Perfect 50Hz Signal - {num_waves} Waves (Full View)",
            "Signal Detail - First 3 Cycles (0-60ms)",
            "FFT Spectrum - Frequency Domain"
        ],
        vertical_spacing=0.08
    )
    
    # Plot 1: Full signal
    fig.add_trace(
        go.Scatter(
            x=df['time_s'], 
            y=df['distorted_signal'],
            name='Perfect 50Hz', 
            line=dict(color='blue', width=2)
        ),
        row=1, col=1
    )
    
    # Plot 2: Detail view of first 3 cycles (60ms)
    detail_mask = df['time_s'] <= 0.06
    fig.add_trace(
        go.Scatter(
            x=df.loc[detail_mask, 'time_s'], 
            y=df.loc[detail_mask, 'distorted_signal'],
            name='Signal Detail', 
            line=dict(color='darkblue', width=2),
            showlegend=False
        ),
        row=2, col=1
    )
    
    # Add zero-crossing markers for detail view
    detail_df = df.loc[detail_mask].copy()
    zero_crossings = []
    for i in range(1, len(detail_df)):
        if (detail_df.iloc[i]['distorted_signal'] >= 0) != (detail_df.iloc[i-1]['distorted_signal'] >= 0):
            zero_crossings.append(detail_df.iloc[i])
    
    if zero_crossings:
        zc_df = pd.DataFrame(zero_crossings)
        fig.add_trace(
            go.Scatter(
                x=zc_df['time_s'],
                y=zc_df['distorted_signal'],
                mode='markers',
                name='Zero Crossings',
                marker=dict(color='red', size=8, symbol='x'),
                showlegend=False
            ),
            row=2, col=1
        )
    
    # Plot 3: FFT Spectrum
    from scipy.fft import fft, fftfreq
    
    # Calculate FFT
    fft_values = fft(df['distorted_signal'].values)
    fft_freqs = fftfreq(len(df), 1/20000)  # 20kHz sampling rate
    
    # Only positive frequencies up to 1kHz
    pos_mask = (fft_freqs > 0) & (fft_freqs <= 1000)
    fft_magnitude = np.abs(fft_values[pos_mask])
    fft_freqs_pos = fft_freqs[pos_mask]
    
    fig.add_trace(
        go.Scatter(
            x=fft_freqs_pos, 
            y=fft_magnitude,
            mode='lines',
            name='FFT Magnitude',
            line=dict(color='green', width=2),
            showlegend=False
        ),
        row=3, col=1
    )
    
    # Add vertical line at 50Hz
    fig.add_vline(x=50, line_dash="dash", line_color="red", 
                 annotation_text="50Hz", row=3, col=1)
    
    # Update layout
    fig.update_layout(
        title=f'Perfect 50Hz Signal Generation - {num_waves} Waves<br>' +
              '<sub>Mathematically perfect sine wave, no disturbances</sub>',
        height=900,
        width=1200,
        showlegend=True,
        plot_bgcolor='white'
    )
    
    # Update axes
    fig.update_xaxes(title_text="Time [s]", showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(title_text="Amplitude", showgrid=True, gridwidth=1, gridcolor='lightgray')
    
    fig.update_xaxes(title_text="Time [s]", row=2, col=1)
    fig.update_yaxes(title_text="Amplitude", row=2, col=1)
    
    fig.update_xaxes(title_text="Frequency [Hz]", row=3, col=1)
    fig.update_yaxes(title_text="Magnitude", row=3, col=1)
    
    return fig


def print_signal_statistics(df: pd.DataFrame, num_waves: int):
    """Print detailed statistics of the perfect signal"""
    
    print(f"\nPERFECT SIGNAL STATISTICS:")
    print(f"=" * 40)
    
    signal = df['distorted_signal'].values
    time = df['time_s'].values
    
    # Basic statistics
    print(f"Signal Properties:")
    print(f"   RMS value: {np.sqrt(np.mean(signal**2)):.6f}")
    print(f"   Peak value: {np.max(np.abs(signal)):.6f}")
    print(f"   Mean value: {np.mean(signal):.10f} (should be ~0)")
    print(f"   Standard deviation: {np.std(signal):.6f}")
    
    # Frequency analysis
    duration = time[-1] - time[0]
    measured_waves = duration * 50  # Should equal num_waves exactly
    print(f"\nFrequency Analysis:")
    print(f"   Requested waves: {num_waves}")
    print(f"   Measured waves: {measured_waves:.6f}")
    print(f"   Wave accuracy: {((measured_waves - num_waves)/num_waves)*100:.8f}%")
    
    # Zero-crossing analysis
    zero_crossings = 0
    for i in range(1, len(signal)):
        if (signal[i] >= 0) != (signal[i-1] >= 0):
            zero_crossings += 1
    
    expected_crossings = num_waves * 2  # 2 per wave
    print(f"\nZero-Crossing Analysis:")
    print(f"   Expected crossings: {expected_crossings}")
    print(f"   Detected crossings: {zero_crossings}")
    print(f"   Detection accuracy: {(zero_crossings/expected_crossings)*100:.1f}%")
    
    # Sampling analysis
    sampling_rate = 1 / (time[1] - time[0])
    nyquist = sampling_rate / 2
    print(f"\nSampling Analysis:")
    print(f"   Sampling rate: {sampling_rate:.0f} Hz")
    print(f"   Nyquist frequency: {nyquist:.0f} Hz")
    print(f"   Oversampling ratio: {nyquist/50:.1f}x (vs 50Hz)")


def main():
    """Generate perfect 50Hz signal and save to CSV"""
    
    print("Perfect 50Hz Signal Generator")
    print("=" * 40)
    print("Generates mathematically perfect 50Hz sine wave")
    print("Overwrites existing CSV for ideal testing conditions")
    print()
    
    # Configuration
    num_waves = 30  # Same as original for compatibility
    sampling_rate = 20000  # 20kHz = 50µs intervals
    
    # Generate perfect signal
    perfect_df = generate_perfect_50hz_signal(num_waves, sampling_rate)
    
    # Print statistics
    print_signal_statistics(perfect_df, num_waves)
    
    # Create visualization
    print(f"\nCreating visualization...")
    fig = create_perfect_signal_plot(perfect_df, num_waves)
    
    # Save files (overwrite existing)
    csv_filename = "50hz_signal_30_waves_50us_sampling.csv"
    html_filename = "perfect_50hz_signal.html"
    
    perfect_df.to_csv(csv_filename, index=False, float_format='%.8f')
    fig.write_html(html_filename)
    
    print(f"\nPerfect signal saved:")
    print(f"   Data: {csv_filename} (OVERWRITES existing)")
    print(f"   Plot: {html_filename}")
    
    print(f"\nPerfect 50Hz Signal Generation Complete!")
    print(f"Ready for FIR filter testing with ideal conditions.")


if __name__ == "__main__":
    main()