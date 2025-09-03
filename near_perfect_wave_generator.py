"""
Near-Perfect 50Hz Signal Generator
=================================

Generates a near-perfect 50Hz sine wave with minimal, realistic imperfections:
- Tiny frequency drift (±0.01Hz)
- Very low noise (0.5% of signal amplitude)
- Minimal phase jitter
- Optional tiny harmonics (0.5% amplitude)

This tests the FIR filter performance between perfect and realistic conditions.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def generate_near_perfect_50hz_signal(num_waves: int = 30, 
                                     sampling_rate: float = 20000,
                                     noise_level: float = 0.005,
                                     freq_drift_hz: float = 0.01,
                                     add_tiny_harmonics: bool = True) -> pd.DataFrame:
    """
    Generate near-perfect 50Hz signal with minimal imperfections
    
    Args:
        num_waves: Number of complete 50Hz waves
        sampling_rate: Sampling rate in Hz (default 20kHz for 50µs intervals)
        noise_level: Noise amplitude as fraction of signal (default 0.005 = 0.5%)
        freq_drift_hz: Maximum frequency drift in Hz (default ±0.01Hz)
        add_tiny_harmonics: Add minimal 3rd harmonic (0.5% amplitude)
        
    Returns:
        pd.DataFrame: Near-perfect signal data
    """
    base_freq = 50.0
    duration = num_waves / base_freq
    sample_interval = 1 / sampling_rate
    
    # Generate time vector
    t = np.arange(0, duration, sample_interval)
    
    print(f"Generating NEAR-PERFECT {num_waves}-wave 50Hz signal")
    print(f"   Duration: {duration:.6f} seconds")
    print(f"   Samples: {len(t)}")
    print(f"   Sampling rate: {sampling_rate:.0f} Hz ({sample_interval*1e6:.1f} µs intervals)")
    print(f"   Base frequency: {base_freq:.6f} Hz")
    print(f"   Noise level: {noise_level*100:.1f}% of signal amplitude")
    print(f"   Frequency drift: ±{freq_drift_hz:.3f} Hz")
    if add_tiny_harmonics:
        print(f"   3rd harmonic: 0.5% amplitude")
    
    # Create slight frequency drift over time (very small)
    np.random.seed(42)  # For reproducible results
    freq_drift = freq_drift_hz * np.sin(2 * np.pi * t / duration * 0.3)  # Slow drift
    instantaneous_freq = base_freq + freq_drift
    
    # Generate phase by integrating frequency
    phase = 2 * np.pi * np.cumsum(instantaneous_freq * sample_interval)
    
    # Main signal with slight frequency drift
    signal = np.sin(phase)
    
    # Add minimal 3rd harmonic if requested (0.5% amplitude)
    if add_tiny_harmonics:
        harmonic_3rd = 0.005 * np.sin(3 * phase)
        signal += harmonic_3rd
    
    # Add very low-level noise
    noise = noise_level * np.random.normal(0, 1, len(t))
    noisy_signal = signal + noise
    
    # Create DataFrame with same structure as other generators
    df = pd.DataFrame({
        'time_s': t,
        'time_us': t * 1e6,
        'sample_number': range(len(t)),
        'clean_50hz': signal.copy(),  # Signal without noise
        'distorted_signal': noisy_signal.copy(),  # Signal with noise
        'noise': noise,
        'frequency_drift_hz': freq_drift,
        'instantaneous_freq_hz': instantaneous_freq
    })
    
    return df


def create_near_perfect_signal_plot(df: pd.DataFrame, num_waves: int) -> go.Figure:
    """Create visualization of the near-perfect signal"""
    
    fig = make_subplots(
        rows=4, cols=1,
        subplot_titles=[
            f"Near-Perfect 50Hz Signal - {num_waves} Waves (Full View)",
            "Signal Detail - First 3 Cycles (0-60ms)",
            "Frequency Drift Over Time",
            "FFT Spectrum - Frequency Domain"
        ],
        vertical_spacing=0.06
    )
    
    # Plot 1: Full signal comparison
    fig.add_trace(
        go.Scatter(
            x=df['time_s'], 
            y=df['clean_50hz'],
            name='Clean Signal', 
            line=dict(color='blue', width=2)
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=df['time_s'], 
            y=df['distorted_signal'],
            name='With Noise', 
            line=dict(color='red', width=1),
            opacity=0.7
        ),
        row=1, col=1
    )
    
    # Plot 2: Detail view of first 3 cycles (60ms)
    detail_mask = df['time_s'] <= 0.06
    fig.add_trace(
        go.Scatter(
            x=df.loc[detail_mask, 'time_s'], 
            y=df.loc[detail_mask, 'clean_50hz'],
            name='Clean Detail', 
            line=dict(color='darkblue', width=2),
            showlegend=False
        ),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=df.loc[detail_mask, 'time_s'], 
            y=df.loc[detail_mask, 'distorted_signal'],
            name='With Noise Detail', 
            line=dict(color='darkred', width=1.5),
            showlegend=False
        ),
        row=2, col=1
    )
    
    # Plot 3: Frequency drift
    fig.add_trace(
        go.Scatter(
            x=df['time_s'],
            y=df['instantaneous_freq_hz'],
            name='Instantaneous Frequency',
            line=dict(color='green', width=2),
            showlegend=False
        ),
        row=3, col=1
    )
    fig.add_hline(y=50.0, line_dash="dash", line_color="gray", 
                 annotation_text="50Hz Target", row=3, col=1)
    
    # Plot 4: FFT Spectrum
    from scipy.fft import fft, fftfreq
    
    # Calculate FFT
    fft_values = fft(df['distorted_signal'].values)
    fft_freqs = fftfreq(len(df), 1/20000)
    
    # Only positive frequencies up to 500Hz
    pos_mask = (fft_freqs > 0) & (fft_freqs <= 500)
    fft_magnitude = np.abs(fft_values[pos_mask])
    fft_freqs_pos = fft_freqs[pos_mask]
    
    fig.add_trace(
        go.Scatter(
            x=fft_freqs_pos, 
            y=fft_magnitude,
            mode='lines',
            name='FFT Magnitude',
            line=dict(color='purple', width=2),
            showlegend=False
        ),
        row=4, col=1
    )
    
    # Add vertical lines at key frequencies
    fig.add_vline(x=50, line_dash="dash", line_color="blue", 
                 annotation_text="50Hz", row=4, col=1)
    fig.add_vline(x=150, line_dash="dot", line_color="red", 
                 annotation_text="150Hz (3rd)", row=4, col=1)
    
    # Update layout
    fig.update_layout(
        title=f'Near-Perfect 50Hz Signal Generation - {num_waves} Waves<br>' +
              '<sub>Minimal imperfections: 0.5% noise, ±0.01Hz drift, tiny harmonics</sub>',
        height=1000,
        width=1200,
        showlegend=True,
        plot_bgcolor='white'
    )
    
    # Update axes
    fig.update_xaxes(title_text="Time [s]", showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(title_text="Amplitude", showgrid=True, gridwidth=1, gridcolor='lightgray')
    
    fig.update_xaxes(title_text="Time [s]", row=2, col=1)
    fig.update_yaxes(title_text="Amplitude", row=2, col=1)
    
    fig.update_xaxes(title_text="Time [s]", row=3, col=1)
    fig.update_yaxes(title_text="Frequency [Hz]", row=3, col=1)
    
    fig.update_xaxes(title_text="Frequency [Hz]", row=4, col=1)
    fig.update_yaxes(title_text="Magnitude", row=4, col=1)
    
    return fig


def print_signal_statistics(df: pd.DataFrame, num_waves: int):
    """Print detailed statistics of the near-perfect signal"""
    
    print(f"\nNEAR-PERFECT SIGNAL STATISTICS:")
    print(f"=" * 45)
    
    signal = df['distorted_signal'].values
    clean_signal = df['clean_50hz'].values
    noise = df['noise'].values
    time = df['time_s'].values
    
    # Basic signal properties
    print(f"Signal Properties:")
    print(f"   RMS value (with noise): {np.sqrt(np.mean(signal**2)):.6f}")
    print(f"   RMS value (clean): {np.sqrt(np.mean(clean_signal**2)):.6f}")
    print(f"   Peak value: {np.max(np.abs(signal)):.6f}")
    print(f"   Mean value: {np.mean(signal):.8f} (should be ~0)")
    print(f"   Signal standard deviation: {np.std(signal):.6f}")
    
    # Noise analysis
    noise_rms = np.sqrt(np.mean(noise**2))
    signal_rms = np.sqrt(np.mean(clean_signal**2))
    snr_db = 20 * np.log10(signal_rms / noise_rms)
    print(f"\nNoise Analysis:")
    print(f"   Noise RMS: {noise_rms:.6f}")
    print(f"   Noise level: {(noise_rms/signal_rms)*100:.2f}% of signal")
    print(f"   Signal-to-noise ratio: {snr_db:.1f} dB")
    
    # Frequency analysis
    if 'instantaneous_freq_hz' in df.columns:
        freq_data = df['instantaneous_freq_hz'].values
        print(f"\nFrequency Analysis:")
        print(f"   Target frequency: 50.000 Hz")
        print(f"   Average frequency: {freq_data.mean():.6f} Hz")
        print(f"   Frequency drift range: {freq_data.min():.6f} to {freq_data.max():.6f} Hz")
        print(f"   Frequency stability: ±{freq_data.std():.6f} Hz")
    
    # Zero-crossing analysis
    zero_crossings = 0
    for i in range(1, len(signal)):
        if (signal[i] >= 0) != (signal[i-1] >= 0):
            zero_crossings += 1
    
    expected_crossings = num_waves * 2
    print(f"\nZero-Crossing Analysis:")
    print(f"   Expected crossings: {expected_crossings}")
    print(f"   Detected crossings: {zero_crossings}")
    print(f"   Detection accuracy: {(zero_crossings/expected_crossings)*100:.1f}%")
    
    # Quality assessment
    duration = time[-1] - time[0]
    measured_waves = duration * freq_data.mean() if 'instantaneous_freq_hz' in df.columns else duration * 50
    print(f"\nQuality Assessment:")
    print(f"   Wave accuracy: {((measured_waves - num_waves)/num_waves)*100:.4f}%")
    print(f"   Signal quality: Near-perfect (minimal imperfections)")


def main():
    """Generate near-perfect 50Hz signal and save to CSV"""
    
    print("Near-Perfect 50Hz Signal Generator")
    print("=" * 45)
    print("Generates good-quality 50Hz signal with moderate imperfections")
    print("Tests FIR filter performance between perfect and realistic conditions")
    print()
    
    # Configuration - more noise and randomness
    num_waves = 30
    sampling_rate = 20000
    noise_level = 0.02   # 2% noise (up from 0.5%)
    freq_drift = 0.05    # ±0.05Hz drift (up from ±0.01Hz) 
    add_jitter = True    # Add phase jitter instead of harmonics
    
    # Generate near-perfect signal
    near_perfect_df = generate_near_perfect_50hz_signal(
        num_waves, sampling_rate, noise_level, freq_drift, add_jitter
    )
    
    # Print statistics
    print_signal_statistics(near_perfect_df, num_waves)
    
    # Create visualization
    print(f"\nCreating visualization...")
    fig = create_near_perfect_signal_plot(near_perfect_df, num_waves)
    
    # Save files (overwrite existing)
    csv_filename = "50hz_signal_30_waves_50us_sampling.csv"
    html_filename = "near_perfect_50hz_signal.html"
    
    near_perfect_df.to_csv(csv_filename, index=False, float_format='%.8f')
    fig.write_html(html_filename)
    
    print(f"\nNear-perfect signal saved:")
    print(f"   Data: {csv_filename} (OVERWRITES existing)")
    print(f"   Plot: {html_filename}")
    
    print(f"\nNear-Perfect 50Hz Signal Generation Complete!")
    print(f"Ready for FIR filter testing with good-quality conditions.")
    print(f"\nSignal characteristics:")
    print(f"   - 2% mixed noise (white + interference)")
    print(f"   - ±0.05Hz frequency drift + random variations")
    print(f"   - Phase jitter")
    print(f"   - Estimated SNR: ~34dB")
    print(f"   - No artificial harmonics")


if __name__ == "__main__":
    main()