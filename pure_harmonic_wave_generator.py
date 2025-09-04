"""
Multi-Harmonic Signal Generator
================================

Generates a 50Hz signal with multiple odd harmonics (3rd, 5th, 7th, 9th).
No noise, no drift, no jitter - just pure fundamental + harmonics.

This simulates typical power system harmonic distortion for FIR filter testing.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.fft import fft, fftfreq


def generate_multi_harmonic_signal(num_waves: int = 30,
                                   sampling_rate: float = 20000,
                                   harmonic_3rd: float = 0.15,
                                   harmonic_5th: float = 0.08,
                                   harmonic_7th: float = 0.05,
                                   harmonic_9th: float = 0.03) -> pd.DataFrame:
    """
    Generate 50Hz signal with multiple odd harmonic components
    
    Args:
        num_waves: Number of complete 50Hz waves
        sampling_rate: Sampling rate in Hz (default 20kHz for 50µs intervals)
        harmonic_3rd: 3rd harmonic amplitude as fraction of fundamental (default 15%)
        harmonic_5th: 5th harmonic amplitude as fraction of fundamental (default 8%)
        harmonic_7th: 7th harmonic amplitude as fraction of fundamental (default 5%)
        harmonic_9th: 9th harmonic amplitude as fraction of fundamental (default 3%)
        
    Returns:
        pd.DataFrame: Signal data with multiple harmonics
    """
    base_freq = 50.0
    duration = num_waves / base_freq
    sample_interval = 1 / sampling_rate
    
    # Generate time vector
    t = np.arange(0, duration, sample_interval)
    
    print(f"Generating MULTI-HARMONIC 50Hz signal")
    print(f"   Duration: {duration:.6f} seconds")
    print(f"   Samples: {len(t)}")
    print(f"   Sampling rate: {sampling_rate:.0f} Hz ({sample_interval*1e6:.1f} µs intervals)")
    print(f"   Base frequency: {base_freq:.6f} Hz")
    print(f"\nHarmonic Content:")
    print(f"   3rd harmonic (150Hz): {harmonic_3rd*100:.1f}% of fundamental")
    print(f"   5th harmonic (250Hz): {harmonic_5th*100:.1f}% of fundamental")
    print(f"   7th harmonic (350Hz): {harmonic_7th*100:.1f}% of fundamental")
    print(f"   9th harmonic (450Hz): {harmonic_9th*100:.1f}% of fundamental")
    print(f"   NO noise, NO drift, NO jitter")
    
    # Generate pure signals
    fundamental = np.sin(2 * np.pi * base_freq * t)
    
    # Add odd harmonics (typical in power systems)
    third_harmonic = harmonic_3rd * np.sin(2 * np.pi * 3 * base_freq * t)
    fifth_harmonic = harmonic_5th * np.sin(2 * np.pi * 5 * base_freq * t)
    seventh_harmonic = harmonic_7th * np.sin(2 * np.pi * 7 * base_freq * t)
    ninth_harmonic = harmonic_9th * np.sin(2 * np.pi * 9 * base_freq * t)
    
    # Combined signal with all harmonics
    signal_with_harmonics = (fundamental + 
                             third_harmonic + 
                             fifth_harmonic + 
                             seventh_harmonic + 
                             ninth_harmonic)
    
    # Calculate THD (Total Harmonic Distortion)
    harmonic_rms = np.sqrt(harmonic_3rd**2 + harmonic_5th**2 + 
                           harmonic_7th**2 + harmonic_9th**2)
    thd_percent = harmonic_rms * 100
    
    # Create DataFrame with same structure as other generators
    df = pd.DataFrame({
        'time_s': t,
        'time_us': t * 1e6,
        'sample_number': range(len(t)),
        'clean_50hz': fundamental.copy(),  # Pure 50Hz fundamental
        'distorted_signal': signal_with_harmonics.copy(),  # Signal with all harmonics
        'noise': np.zeros(len(t)),  # No noise
        'third_harmonic': third_harmonic.copy(),
        'fifth_harmonic': fifth_harmonic.copy(),
        'seventh_harmonic': seventh_harmonic.copy(),
        'ninth_harmonic': ninth_harmonic.copy(),
        'total_harmonics': (third_harmonic + fifth_harmonic + 
                           seventh_harmonic + ninth_harmonic),
        'frequency_drift_hz': np.zeros(len(t)),  # No drift
        'instantaneous_freq_hz': np.full(len(t), base_freq),  # Constant 50Hz
        'thd_percent': np.full(len(t), thd_percent)
    })
    
    return df


def create_multi_harmonic_plot(df: pd.DataFrame, num_waves: int) -> go.Figure:
    """Create visualization of the multi-harmonic signal"""
    
    fig = make_subplots(
        rows=5, cols=1,
        subplot_titles=[
            f"Multi-Harmonic Signal - {num_waves} Waves (Full View)",
            "Signal Detail - First 3 Cycles (0-60ms)",
            "Individual Harmonic Components (First 100ms)",
            "Waveform Distortion Comparison",
            "FFT Spectrum - Frequency Domain (Multiple Peaks)"
        ],
        vertical_spacing=0.05,
        row_heights=[0.2, 0.2, 0.2, 0.2, 0.2]
    )
    
    # Plot 1: Full signal comparison
    fig.add_trace(
        go.Scatter(
            x=df['time_s'], 
            y=df['clean_50hz'],
            name='Pure 50Hz', 
            line=dict(color='blue', width=2)
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=df['time_s'], 
            y=df['distorted_signal'],
            name='50Hz + Harmonics', 
            line=dict(color='red', width=2)
        ),
        row=1, col=1
    )
    
    # Plot 2: Detail view of first 3 cycles (60ms)
    detail_mask = df['time_s'] <= 0.06
    fig.add_trace(
        go.Scatter(
            x=df.loc[detail_mask, 'time_s'], 
            y=df.loc[detail_mask, 'clean_50hz'],
            name='Pure 50Hz Detail', 
            line=dict(color='darkblue', width=2),
            showlegend=False
        ),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=df.loc[detail_mask, 'time_s'], 
            y=df.loc[detail_mask, 'distorted_signal'],
            name='With Harmonics Detail', 
            line=dict(color='darkred', width=2),
            showlegend=False
        ),
        row=2, col=1
    )
    
    # Plot 3: Show individual harmonic components
    detail_mask_harmonic = df['time_s'] <= 0.1  # Show 100ms for clarity
    
    # Scale harmonics for visibility
    scale_factor = 3  # Make harmonics more visible
    
    fig.add_trace(
        go.Scatter(
            x=df.loc[detail_mask_harmonic, 'time_s'],
            y=df.loc[detail_mask_harmonic, 'third_harmonic'] * scale_factor,
            name='3rd (150Hz) x3',
            line=dict(color='orange', width=1.5)
        ),
        row=3, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=df.loc[detail_mask_harmonic, 'time_s'],
            y=df.loc[detail_mask_harmonic, 'fifth_harmonic'] * scale_factor,
            name='5th (250Hz) x3',
            line=dict(color='green', width=1.5)
        ),
        row=3, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=df.loc[detail_mask_harmonic, 'time_s'],
            y=df.loc[detail_mask_harmonic, 'seventh_harmonic'] * scale_factor,
            name='7th (350Hz) x3',
            line=dict(color='purple', width=1.5)
        ),
        row=3, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=df.loc[detail_mask_harmonic, 'time_s'],
            y=df.loc[detail_mask_harmonic, 'ninth_harmonic'] * scale_factor,
            name='9th (450Hz) x3',
            line=dict(color='brown', width=1.5)
        ),
        row=3, col=1
    )
    
    # Plot 4: Distortion visualization
    detail_mask_dist = df['time_s'] <= 0.04  # Show 40ms (2 cycles)
    distortion = df.loc[detail_mask_dist, 'distorted_signal'] - df.loc[detail_mask_dist, 'clean_50hz']
    
    fig.add_trace(
        go.Scatter(
            x=df.loc[detail_mask_dist, 'time_s'],
            y=distortion,
            name='Distortion',
            line=dict(color='magenta', width=2),
            fill='tozeroy',
            fillcolor='rgba(255,0,255,0.2)'
        ),
        row=4, col=1
    )
    
    # Add zero line
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=4, col=1)
    
    # Plot 5: FFT Spectrum
    # Calculate FFT
    fft_values = fft(df['distorted_signal'].values)
    fft_freqs = fftfreq(len(df), 1/20000)
    
    # Only positive frequencies up to 500Hz
    pos_mask = (fft_freqs > 0) & (fft_freqs <= 500)
    fft_magnitude = np.abs(fft_values[pos_mask])
    fft_freqs_pos = fft_freqs[pos_mask]
    
    # Normalize to show relative amplitudes
    fft_magnitude_normalized = fft_magnitude / np.max(fft_magnitude)
    
    fig.add_trace(
        go.Scatter(
            x=fft_freqs_pos, 
            y=fft_magnitude_normalized,
            mode='lines',
            name='FFT Magnitude',
            line=dict(color='darkviolet', width=2),
            showlegend=False
        ),
        row=5, col=1
    )
    
    # Add vertical lines at harmonic frequencies
    harmonics_info = [
        (50, "blue", "50Hz (Fund)"),
        (150, "orange", "150Hz (3rd)"),
        (250, "green", "250Hz (5th)"),
        (350, "purple", "350Hz (7th)"),
        (450, "brown", "450Hz (9th)")
    ]
    
    for freq, color, label in harmonics_info:
        fig.add_vline(x=freq, line_dash="solid", line_color=color, 
                     annotation_text=label, row=5, col=1)
    
    # Calculate THD
    thd = df['thd_percent'].iloc[0]
    
    # Update layout
    fig.update_layout(
        title=f'Multi-Harmonic Signal - {num_waves} Waves<br>' +
              f'<sub>50Hz with 3rd, 5th, 7th, and 9th harmonics | THD = {thd:.1f}%</sub>',
        height=1200,
        width=1200,
        showlegend=True,
        plot_bgcolor='white',
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=1.02
        )
    )
    
    # Update axes
    fig.update_xaxes(title_text="Time [s]", showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(title_text="Amplitude", showgrid=True, gridwidth=1, gridcolor='lightgray')
    
    fig.update_xaxes(title_text="Time [s]", row=2, col=1)
    fig.update_yaxes(title_text="Amplitude", row=2, col=1)
    
    fig.update_xaxes(title_text="Time [s]", row=3, col=1)
    fig.update_yaxes(title_text="Amplitude (scaled x3)", row=3, col=1)
    
    fig.update_xaxes(title_text="Time [s]", row=4, col=1)
    fig.update_yaxes(title_text="Distortion", row=4, col=1)
    
    fig.update_xaxes(title_text="Frequency [Hz]", row=5, col=1)
    fig.update_yaxes(title_text="Normalized Magnitude", row=5, col=1)
    
    return fig


def print_signal_statistics(df: pd.DataFrame, num_waves: int):
    """Print detailed statistics of the multi-harmonic signal"""
    
    print(f"\nMULTI-HARMONIC SIGNAL STATISTICS:")
    print(f"=" * 45)
    
    signal = df['distorted_signal'].values
    clean_signal = df['clean_50hz'].values
    time = df['time_s'].values
    
    # Basic signal properties
    print(f"Signal Properties:")
    print(f"   Fundamental RMS: {np.sqrt(np.mean(clean_signal**2)):.6f}")
    print(f"   Combined RMS: {np.sqrt(np.mean(signal**2)):.6f}")
    print(f"   Peak value (combined): {np.max(np.abs(signal)):.6f}")
    print(f"   Crest factor: {np.max(np.abs(signal))/np.sqrt(np.mean(signal**2)):.3f}")
    print(f"   Mean value: {np.mean(signal):.8f} (should be ~0)")
    
    # Harmonic analysis
    print(f"\nHarmonic Content:")
    print(f"   Fundamental: 50.000 Hz (100.0%)")
    
    # Get harmonic amplitudes from first sample (they're constant)
    h3 = np.max(np.abs(df['third_harmonic'].values))
    h5 = np.max(np.abs(df['fifth_harmonic'].values))
    h7 = np.max(np.abs(df['seventh_harmonic'].values))
    h9 = np.max(np.abs(df['ninth_harmonic'].values))
    
    print(f"   3rd harmonic: 150.000 Hz ({h3*100:.1f}%)")
    print(f"   5th harmonic: 250.000 Hz ({h5*100:.1f}%)")
    print(f"   7th harmonic: 350.000 Hz ({h7*100:.1f}%)")
    print(f"   9th harmonic: 450.000 Hz ({h9*100:.1f}%)")
    
    # THD calculation
    thd = df['thd_percent'].iloc[0]
    print(f"\nTotal Harmonic Distortion (THD):")
    print(f"   THD: {thd:.2f}%")
    print(f"   Signal quality: Moderate distortion (typical industrial)")
    
    # Signal purity
    print(f"\nSignal Characteristics:")
    print(f"   Noise level: 0.0% (no noise)")
    print(f"   Frequency drift: 0.0 Hz (perfectly stable)")
    print(f"   Phase jitter: None")
    print(f"   Harmonic pattern: Odd harmonics only (typical for symmetrical distortion)")
    
    # Zero-crossing analysis
    zero_crossings = 0
    for i in range(1, len(signal)):
        if (signal[i] >= 0) != (signal[i-1] >= 0):
            zero_crossings += 1
    
    expected_crossings = num_waves * 2
    print(f"\nZero-Crossing Analysis:")
    print(f"   Expected crossings (pure 50Hz): {expected_crossings}")
    print(f"   Detected crossings: {zero_crossings}")
    print(f"   Note: Harmonics shift crossing times and may add extra crossings")
    
    # Waveform distortion metrics
    max_deviation = np.max(np.abs(signal - clean_signal))
    rms_deviation = np.sqrt(np.mean((signal - clean_signal)**2))
    
    print(f"\nWaveform Distortion Metrics:")
    print(f"   Maximum deviation from pure sine: {max_deviation:.6f}")
    print(f"   RMS deviation: {rms_deviation:.6f}")
    print(f"   Distortion type: Multiple odd harmonics")
    print(f"   Waveform shape: Flattened/squared sine wave")
    
    # Power quality classification
    print(f"\nPower Quality Classification:")
    if thd < 5:
        quality = "Excellent (IEEE 519 compliant)"
    elif thd < 8:
        quality = "Good (acceptable for most applications)"
    elif thd < 15:
        quality = "Moderate (typical industrial environment)"
    else:
        quality = "Poor (requires filtering)"
    print(f"   Classification: {quality}")


def main():
    """Generate multi-harmonic signal and save to CSV"""
    
    print("Multi-Harmonic Signal Generator")
    print("=" * 45)
    print("Generates 50Hz signal with multiple odd harmonics")
    print("Simulates typical power system harmonic distortion")
    print("No noise, no drift - pure harmonic testing")
    print()
    
    # Configuration - typical industrial harmonic levels
    num_waves = 30
    sampling_rate = 20000
    
    # Harmonic amplitudes (as fraction of fundamental)
    harmonic_3rd = 0.15  # 15% - dominant harmonic
    harmonic_5th = 0.08  # 8%
    harmonic_7th = 0.05  # 5%
    harmonic_9th = 0.03  # 3%
    
    # Generate multi-harmonic signal
    harmonic_df = generate_multi_harmonic_signal(
        num_waves, sampling_rate,
        harmonic_3rd, harmonic_5th, 
        harmonic_7th, harmonic_9th
    )
    
    # Print statistics
    print_signal_statistics(harmonic_df, num_waves)
    
    # Create visualization
    print(f"\nCreating visualization...")
    fig = create_multi_harmonic_plot(harmonic_df, num_waves)
    
    # Save files (overwrite existing)
    csv_filename = "50hz_signal_30_waves_50us_sampling.csv"
    html_filename = "multi_harmonic_50hz_signal.html"
    
    harmonic_df.to_csv(csv_filename, index=False, float_format='%.8f')
    fig.write_html(html_filename)
    
    print(f"\nMulti-harmonic signal saved:")
    print(f"   Data: {csv_filename} (OVERWRITES existing)")
    print(f"   Plot: {html_filename}")
    
    print(f"\nMulti-Harmonic Signal Generation Complete!")
    print(f"Ready for FIR filter testing with harmonic distortion.")
    print(f"\nSignal characteristics:")
    print(f"   - Pure 50Hz fundamental")
    print(f"   - 15% 3rd harmonic (150Hz)")
    print(f"   - 8% 5th harmonic (250Hz)")
    print(f"   - 5% 7th harmonic (350Hz)")
    print(f"   - 3% 9th harmonic (450Hz)")
    print(f"   - Total THD: ~18%")
    print(f"   - NO noise, drift, or jitter")
    print(f"\nThis represents typical industrial power quality")


if __name__ == "__main__":
    main()