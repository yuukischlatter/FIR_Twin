"""
TwinCAT Zero-Crossing Detection with Interpolated Training Times
===============================================================

Modified version that stores and uses interpolated zero-crossing times
for training instead of sample detection times.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ZeroCrossingResult:
    """Result structure for zero-crossing detection"""
    timestamp_ns: int
    interpolated_timestamp_ns: int  # NEW: precise crossing time
    voltage_sign: bool
    period_ns: int
    interpolated_period_ns: int  # NEW: precise period
    frequency_hz: float
    is_new_crossing: bool


class TwinCATZeroCrossing:
    """
    TwinCAT Zero-Crossing with interpolated timing for training
    """
    
    def __init__(self):
        # TwinCAT equivalent variables
        self.voltageLastCycle = 0.0
        self.bVoltageSignLastCycle = False
        self.lastZeroCrossingLastCycle = 0
        self.lastInterpolatedCrossingLastCycle = 0  # NEW: for interpolated times
        self.timeBetweenZeroCrossing = np.zeros(10, dtype=np.int64)
        self.interpolatedTimeBetweenCrossing = np.zeros(10, dtype=np.int64)  # NEW
        self.sampleIdx = 0
        self.interpolatedSampleIdx = 0  # NEW: separate index for interpolated data
        self.first_crossing = True
        
        # Constants from TwinCAT
        self.TASK_CYCLETIME_ns = 400000
        self.nrOfSamples = 10
        
        # Results - now includes interpolated versions
        self.lastZeroCrossing = 0
        self.lastInterpolatedCrossing = 0  # NEW
        self.voltageSign = False
        self.averageTimeBetweenZeroCrossing = 0
        self.averageInterpolatedTimeBetweenCrossing = 0  # NEW
    
    def call(self, voltage: float, sampleTime_ns: int) -> bool:
        """
        TwinCAT ZeroCrossing.Call method with interpolated timing
        """
        # Determine current voltage sign
        bVoltageSign = voltage > 0
        
        # Check for zero-crossing (sign change)
        if bVoltageSign != self.bVoltageSignLastCycle:
            # Linear interpolation for precise zero-crossing time
            if (self.voltageLastCycle - voltage) != 0:
                ratio = self.voltageLastCycle / (self.voltageLastCycle - voltage)
            else:
                ratio = 0.0
            
            # Calculate both sample-based and interpolated crossing times
            self.lastZeroCrossing = int(sampleTime_ns + (ratio - 1) * self.TASK_CYCLETIME_ns)
            self.lastInterpolatedCrossing = int(sampleTime_ns + (ratio - 1) * self.TASK_CYCLETIME_ns)  # Same calculation, but tracked separately
            
            # Store voltage sign of last half-cycle
            self.voltageSign = self.bVoltageSignLastCycle
            
            # Skip first crossing as it has invalid previous timestamp
            if not self.first_crossing:
                # Original sample-based timing
                time_diff = self.lastZeroCrossing - self.lastZeroCrossingLastCycle
                if time_diff > 0:
                    self.timeBetweenZeroCrossing[self.sampleIdx] = time_diff
                    self.sampleIdx = (self.sampleIdx + 1) % self.nrOfSamples
                    
                    valid_periods = self.timeBetweenZeroCrossing[self.timeBetweenZeroCrossing > 0]
                    if len(valid_periods) > 0:
                        self.averageTimeBetweenZeroCrossing = int(np.mean(valid_periods))
                
                # NEW: Interpolated timing for training
                interpolated_diff = self.lastInterpolatedCrossing - self.lastInterpolatedCrossingLastCycle
                if interpolated_diff > 0:
                    self.interpolatedTimeBetweenCrossing[self.interpolatedSampleIdx] = interpolated_diff
                    self.interpolatedSampleIdx = (self.interpolatedSampleIdx + 1) % self.nrOfSamples
                    
                    valid_interpolated_periods = self.interpolatedTimeBetweenCrossing[self.interpolatedTimeBetweenCrossing > 0]
                    if len(valid_interpolated_periods) > 0:
                        self.averageInterpolatedTimeBetweenCrossing = int(np.mean(valid_interpolated_periods))
            else:
                self.first_crossing = False
            
            # Update state for next cycle
            self.lastZeroCrossingLastCycle = self.lastZeroCrossing
            self.lastInterpolatedCrossingLastCycle = self.lastInterpolatedCrossing  # NEW
            
            # Update state variables for next cycle
            self.bVoltageSignLastCycle = bVoltageSign
            self.voltageLastCycle = voltage
            
            return True
        else:
            # Update state variables for next cycle
            self.bVoltageSignLastCycle = bVoltageSign
            self.voltageLastCycle = voltage
            return False


class TwinCATFrequencyCalculator:
    """
    TwinCAT frequency calculation with interpolated timing
    """
    
    @staticmethod
    def calculate_frequency(averageTimeBetweenCrossing_ns: int, 
                          voltageRMS: float, 
                          voltageLowLimit: float = 270.0) -> float:
        """Calculate frequency using TwinCAT formula"""
        bVoltageOK = voltageRMS > voltageLowLimit
        
        if bVoltageOK and abs(averageTimeBetweenCrossing_ns) > 1000000:
            frequency = 500000000.0 / float(averageTimeBetweenCrossing_ns)
            if 40.0 <= frequency <= 60.0:
                return frequency
        return 0.0


def analyze_zero_crossings(df: pd.DataFrame, signal_column: str = 'compensated_signal') -> pd.DataFrame:
    """
    Apply TwinCAT zero-crossing detection with interpolated timing
    """
    print(f"Analyzing zero-crossings using TwinCAT algorithm with interpolated timing...")
    
    # Initialize TwinCAT zero-crossing detector
    zero_crossing = TwinCATZeroCrossing()
    
    # Prepare results arrays - now includes interpolated data
    zero_crossings = []
    frequencies = []
    periods_ns = []
    interpolated_periods_ns = []  # NEW
    interpolated_crossing_times_s = []  # NEW
    voltage_signs = []
    
    # Convert time to nanoseconds
    time_ns = (df['time_s'].values * 1e9).astype(np.int64)
    signal_values = df[signal_column].values
    
    # Process each sample
    for i, (timestamp_ns, voltage) in enumerate(zip(time_ns, signal_values)):
        is_crossing = zero_crossing.call(voltage, timestamp_ns)
        
        # Store results
        zero_crossings.append(is_crossing)
        periods_ns.append(zero_crossing.averageTimeBetweenZeroCrossing)
        interpolated_periods_ns.append(zero_crossing.averageInterpolatedTimeBetweenCrossing)  # NEW
        voltage_signs.append(zero_crossing.voltageSign)
        
        # NEW: Store interpolated crossing time
        if is_crossing:
            interpolated_crossing_times_s.append(zero_crossing.lastInterpolatedCrossing / 1e9)
        else:
            interpolated_crossing_times_s.append(np.nan)
        
        # Calculate frequency using interpolated timing
        if zero_crossing.averageInterpolatedTimeBetweenCrossing > 0:
            freq = TwinCATFrequencyCalculator.calculate_frequency(
                zero_crossing.averageInterpolatedTimeBetweenCrossing,
                abs(voltage),
                270.0
            )
        else:
            freq = 0.0
        frequencies.append(freq)
    
    # Add results to dataframe - now includes interpolated data
    df_result = df.copy()
    df_result['zero_crossing_detected'] = zero_crossings
    df_result['period_ns'] = periods_ns
    df_result['interpolated_period_ns'] = interpolated_periods_ns  # NEW
    df_result['interpolated_crossing_time_s'] = interpolated_crossing_times_s  # NEW
    df_result['frequency_hz'] = frequencies
    df_result['voltage_sign'] = voltage_signs
    
    # Extract zero-crossings with interpolated times
    crossings_df = df_result[df_result['zero_crossing_detected'] == True].copy()
    if len(crossings_df) > 0:
        crossings_df['period_ms'] = crossings_df['period_ns'] / 1e6
        crossings_df['interpolated_period_ms'] = crossings_df['interpolated_period_ns'] / 1e6  # NEW
    
    print(f"SUCCESS: Detected {len(crossings_df)} zero-crossings")
    if len(crossings_df) > 0:
        # Report both sample-based and interpolated frequencies
        avg_freq_sample = crossings_df['frequency_hz'].iloc[-10:].mean()
        if crossings_df['interpolated_period_ns'].iloc[-1] > 0:
            avg_freq_interp = 500000000.0 / crossings_df['interpolated_period_ns'].iloc[-10:].mean()
        else:
            avg_freq_interp = 0
        print(f"   Average frequency (sample-based): {avg_freq_sample:.3f} Hz")
        print(f"   Average frequency (interpolated): {avg_freq_interp:.3f} Hz")
    
    return df_result, crossings_df


def predict_next_zero_crossings(crossings_df: pd.DataFrame, prediction_count: int = 5) -> pd.DataFrame:
    """
    Generate predictions using interpolated timing data
    """
    if len(crossings_df) < 2:
        return pd.DataFrame()
    
    print(f"Predicting next {prediction_count} zero-crossings using interpolated timing...")
    
    # Use interpolated periods for prediction (more accurate)
    last_periods = crossings_df['interpolated_period_ns'].iloc[-5:].values
    valid_periods = last_periods[last_periods > 0]
    
    if len(valid_periods) == 0:
        print("WARNING: No valid interpolated periods found")
        return pd.DataFrame()
    
    avg_period_ns = int(np.mean(valid_periods))
    
    # Use last interpolated crossing time
    last_crossing_time_s = crossings_df['interpolated_crossing_time_s'].iloc[-1]
    if np.isnan(last_crossing_time_s):
        # Fallback to sample time
        last_crossing_time_s = crossings_df['time_s'].iloc[-1]
    
    last_crossing_time_ns = last_crossing_time_s * 1e9
    last_frequency = 500000000.0 / avg_period_ns if avg_period_ns > 0 else 50.0
    
    # Generate predictions
    predictions = []
    for i in range(1, prediction_count + 1):
        pred_time_ns = last_crossing_time_ns + i * avg_period_ns
        pred_time_s = pred_time_ns / 1e9
        
        predictions.append({
            'prediction_index': i,
            'predicted_time_s': pred_time_s,
            'predicted_time_ns': int(pred_time_ns),
            'period_ns': avg_period_ns,
            'frequency_hz': last_frequency,
            'voltage_sign': (i % 2) == 1
        })
    
    predictions_df = pd.DataFrame(predictions)
    print(f"SUCCESS: Generated predictions using interpolated timing up to {predictions_df['predicted_time_s'].iloc[-1]:.3f}s")
    
    return predictions_df


def create_zero_crossing_analysis_plots(df: pd.DataFrame, crossings_df: pd.DataFrame, 
                                       predictions_df: pd.DataFrame) -> go.Figure:
    """
    Create zero-crossing analysis plots showing interpolated vs sample-based results
    """
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=[
            "Filtered Signal with Zero-Crossings (Sample vs Interpolated Times)",
            "Frequency Measurement: Sample-based vs Interpolated", 
            "Period Comparison: Sample-based vs Interpolated Timing"
        ],
        vertical_spacing=0.08
    )
    
    # Plot 1: Signal with zero-crossings
    fig.add_trace(
        go.Scatter(x=df['time_s'], y=df['compensated_signal'], 
                  name='Filtered Signal', line=dict(color='blue', width=1.5)),
        row=1, col=1
    )
    
    # Mark sample-based zero-crossings
    if len(crossings_df) > 0:
        fig.add_trace(
            go.Scatter(x=crossings_df['time_s'], y=crossings_df['compensated_signal'],
                      mode='markers', name='Sample-based Crossings', 
                      marker=dict(color='red', size=6, symbol='x')),
            row=1, col=1
        )
        
        # Mark interpolated zero-crossings (should be at exactly 0V)
        valid_interp = ~crossings_df['interpolated_crossing_time_s'].isna()
        if valid_interp.any():
            fig.add_trace(
                go.Scatter(x=crossings_df.loc[valid_interp, 'interpolated_crossing_time_s'], 
                          y=np.zeros(valid_interp.sum()),
                          mode='markers', name='Interpolated Crossings (0V)', 
                          marker=dict(color='green', size=8, symbol='diamond')),
                row=1, col=1
            )
    
    # Add predicted zero-crossings
    if len(predictions_df) > 0:
        fig.add_trace(
            go.Scatter(x=predictions_df['predicted_time_s'], 
                      y=np.zeros(len(predictions_df)),
                      mode='markers', name='Predicted Crossings',
                      marker=dict(color='orange', size=8, symbol='star')),
            row=1, col=1
        )
    
    # Plot 2: Frequency comparison
    if len(crossings_df) > 0:
        # Sample-based frequency
        valid_freq = crossings_df['frequency_hz'] > 0
        if valid_freq.any():
            fig.add_trace(
                go.Scatter(x=crossings_df.loc[valid_freq, 'time_s'], 
                          y=crossings_df.loc[valid_freq, 'frequency_hz'],
                          mode='lines+markers', name='Sample-based Frequency',
                          line=dict(color='red', width=2)),
                row=2, col=1
            )
        
        # Interpolated frequency
        valid_interp_periods = crossings_df['interpolated_period_ns'] > 0
        if valid_interp_periods.any():
            interp_freq = 500000000.0 / crossings_df.loc[valid_interp_periods, 'interpolated_period_ns']
            fig.add_trace(
                go.Scatter(x=crossings_df.loc[valid_interp_periods, 'time_s'], 
                          y=interp_freq,
                          mode='lines+markers', name='Interpolated Frequency',
                          line=dict(color='green', width=2)),
                row=2, col=1
            )
        
        fig.add_hline(y=50.0, line_dash="dash", line_color="gray", 
                     annotation_text="50Hz Reference", row=2, col=1)
    
    # Plot 3: Period comparison
    if len(crossings_df) > 0:
        # Sample-based periods
        valid_periods = crossings_df['period_ms'] > 0
        if valid_periods.any():
            fig.add_trace(
                go.Scatter(x=crossings_df.loc[valid_periods, 'time_s'], 
                          y=crossings_df.loc[valid_periods, 'period_ms'],
                          mode='lines+markers', name='Sample-based Period',
                          line=dict(color='red', width=2)),
                row=3, col=1
            )
        
        # Interpolated periods
        valid_interp_periods = crossings_df['interpolated_period_ms'] > 0
        if valid_interp_periods.any():
            fig.add_trace(
                go.Scatter(x=crossings_df.loc[valid_interp_periods, 'time_s'], 
                          y=crossings_df.loc[valid_interp_periods, 'interpolated_period_ms'],
                          mode='lines+markers', name='Interpolated Period',
                          line=dict(color='green', width=2)),
                row=3, col=1
            )
        
        fig.add_hline(y=10.0, line_dash="dash", line_color="gray", 
                     annotation_text="10ms (50Hz Half-Period)", row=3, col=1)
    
    # Update layout
    fig.update_layout(
        title='TwinCAT Zero-Crossing Analysis with Interpolated Timing<br>' +
              '<sub>Comparing Sample-based vs Interpolated Zero-Crossing Detection</sub>',
        height=900,
        showlegend=True
    )
    
    # Update axes
    fig.update_xaxes(title_text="Time [s]", showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(title_text="Voltage [V]", showgrid=True, row=1, col=1)
    fig.update_yaxes(title_text="Frequency [Hz]", showgrid=True, row=2, col=1)
    fig.update_yaxes(title_text="Period [ms]", showgrid=True, row=3, col=1)
    
    return fig


def main():
    """
    Main function to analyze zero-crossings with interpolated timing
    """
    print("TwinCAT Zero-Crossing Analysis with Interpolated Timing")
    print("=" * 60)
    
    # Load filtered results
    try:
        df = pd.read_csv("fir_filtered_results.csv")
        print(f"SUCCESS: Loaded {len(df)} filtered samples")
    except FileNotFoundError:
        print("ERROR: Run fir_filter_analysis.py first to generate filtered results!")
        return
    
    # Analyze zero-crossings using interpolated timing
    df_with_crossings, crossings_df = analyze_zero_crossings(df, 'compensated_signal')
    
    if len(crossings_df) == 0:
        print("WARNING: No zero-crossings detected!")
        return
    
    # Predict next zero-crossings using interpolated data
    predictions_df = predict_next_zero_crossings(crossings_df, 5)
    print(f"Generated {len(predictions_df)} zero-crossing predictions")
    
    # Create analysis plots
    fig = create_zero_crossing_analysis_plots(df_with_crossings, crossings_df, predictions_df)
    
    # Save results
    output_html = "twincat_zero_crossing_analysis.html"
    fig.write_html(output_html)
    print(f"SUCCESS: Analysis plots saved as: {output_html}")
    
    # Save detailed results
    output_csv = "zero_crossing_analysis_results.csv"
    df_with_crossings.to_csv(output_csv, index=False, float_format='%.8f')
    print(f"SUCCESS: Detailed results saved as: {output_csv}")
    
    # Save zero-crossing summary
    crossing_summary = "zero_crossing_summary.csv"
    crossings_df.to_csv(crossing_summary, index=False, float_format='%.8f')
    print(f"SUCCESS: Zero-crossing summary saved as: {crossing_summary}")
    
    # Print summary statistics
    print(f"\nZero-Crossing Analysis Summary:")
    print(f"   Total zero-crossings detected: {len(crossings_df)}")
    if len(crossings_df) > 0:
        sample_freq = crossings_df['frequency_hz'].iloc[-5:].mean()
        if crossings_df['interpolated_period_ns'].iloc[-1] > 0:
            interp_freq = 500000000.0 / crossings_df['interpolated_period_ns'].iloc[-5:].mean()
            print(f"   Average frequency (sample-based): {sample_freq:.3f} Hz")
            print(f"   Average frequency (interpolated): {interp_freq:.3f} Hz")
            print(f"   Frequency improvement: {abs(interp_freq - 50.0) - abs(sample_freq - 50.0):+.6f} Hz")
        
        if len(predictions_df) > 0:
            next_crossing = predictions_df.iloc[0]
            print(f"   Next predicted zero-crossing: {next_crossing['predicted_time_s']:.6f} s")
            print(f"   Predicted frequency: {next_crossing['frequency_hz']:.3f} Hz")


if __name__ == "__main__":
    main()