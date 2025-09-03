"""
TwinCAT Zero-Crossing Detection and Frequency Calculation - Clean Version
=========================================================================

1:1 Python replica of TwinCAT ZeroCrossing.TcPOU and related functions
Used for precise 50Hz mains frequency detection in welding applications.

Company: Schlatter Industries AG
Application: SWEP 30 Welding System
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
    voltage_sign: bool  # True for positive half-cycle
    period_ns: int
    frequency_hz: float
    is_new_crossing: bool


class TwinCATZeroCrossing:
    """
    1:1 Replica of TwinCAT ZeroCrossing.TcPOU
    
    Original TwinCAT Logic:
    - Sign change detection with linear interpolation
    - Rolling average over 10 zero-crossings
    - Precise timestamp calculation
    """
    
    def __init__(self):
        # TwinCAT equivalent variables
        self.voltageLastCycle = 0.0
        self.bVoltageSignLastCycle = False
        self.lastZeroCrossingLastCycle = 0
        self.timeBetweenZeroCrossing = np.zeros(10, dtype=np.int64)
        self.sampleIdx = 0
        self.first_crossing = True
        
        # Constants from TwinCAT
        self.TASK_CYCLETIME_ns = 400000  # 400µs task cycle
        self.nrOfSamples = 10
        
        # Results
        self.lastZeroCrossing = 0
        self.voltageSign = False
        self.averageTimeBetweenZeroCrossing = 0
    
    def call(self, voltage: float, sampleTime_ns: int) -> bool:
        """
        TwinCAT ZeroCrossing.Call method replica
        
        Args:
            voltage: Current voltage sample
            sampleTime_ns: Sample timestamp in nanoseconds
            
        Returns:
            bool: True if zero-crossing detected, False otherwise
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
            
            # Calculate zero-crossing timestamp
            self.lastZeroCrossing = int(sampleTime_ns + (ratio - 1) * self.TASK_CYCLETIME_ns)
            
            # Store voltage sign of last half-cycle
            self.voltageSign = self.bVoltageSignLastCycle
            
            # Skip first crossing as it has invalid previous timestamp
            if not self.first_crossing and self.lastZeroCrossingLastCycle > 0:
                # Calculate time difference
                time_diff = self.lastZeroCrossing - self.lastZeroCrossingLastCycle
                
                # Only store positive time differences (valid periods)
                if time_diff > 0:
                    self.timeBetweenZeroCrossing[self.sampleIdx] = time_diff
                    self.sampleIdx = (self.sampleIdx + 1) % self.nrOfSamples
                    
                    # Calculate average time between zero-crossings
                    valid_periods = self.timeBetweenZeroCrossing[self.timeBetweenZeroCrossing > 0]
                    if len(valid_periods) > 0:
                        self.averageTimeBetweenZeroCrossing = int(np.mean(valid_periods))
            else:
                self.first_crossing = False
            
            # Update state for next cycle
            self.lastZeroCrossingLastCycle = self.lastZeroCrossing
            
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
    TwinCAT frequency calculation logic from FB_EL3783_LxLy
    """
    
    @staticmethod
    def calculate_frequency(averageTimeBetweenZeroCrossing_ns: int, 
                          voltageRMS: float, 
                          voltageLowLimit: float = 270.0) -> float:
        """
        Calculate frequency using TwinCAT formula
        
        TwinCAT Formula: _frequency := 500000000.0 / TO_LREAL(_averageTimeBetweenZeroCrossing);
        """
        bVoltageOK = voltageRMS > voltageLowLimit
        
        if bVoltageOK and abs(averageTimeBetweenZeroCrossing_ns) > 1000000:  # >1ms
            frequency = 500000000.0 / float(averageTimeBetweenZeroCrossing_ns)
        else:
            frequency = 0.0
            
        return frequency


def analyze_zero_crossings(df: pd.DataFrame, signal_column: str = 'compensated_signal') -> pd.DataFrame:
    """
    Apply TwinCAT zero-crossing detection to filtered signal
    """
    print(f"Analyzing zero-crossings using TwinCAT algorithm...")
    
    # Initialize TwinCAT zero-crossing detector
    zero_crossing = TwinCATZeroCrossing()
    
    # Prepare results arrays
    zero_crossings = []
    frequencies = []
    periods_ns = []
    voltage_signs = []
    
    # Convert time to nanoseconds
    time_ns = (df['time_s'].values * 1e9).astype(np.int64)
    signal_values = df[signal_column].values
    
    # Process each sample
    for i, (timestamp_ns, voltage) in enumerate(zip(time_ns, signal_values)):
        # Call TwinCAT zero-crossing detection
        is_crossing = zero_crossing.call(voltage, timestamp_ns)
        
        # Store results
        zero_crossings.append(is_crossing)
        periods_ns.append(zero_crossing.averageTimeBetweenZeroCrossing)
        voltage_signs.append(zero_crossing.voltageSign)
        
        # Calculate frequency using TwinCAT formula
        if zero_crossing.averageTimeBetweenZeroCrossing > 0:
            freq = TwinCATFrequencyCalculator.calculate_frequency(
                zero_crossing.averageTimeBetweenZeroCrossing,
                abs(voltage),
                270.0
            )
        else:
            freq = 0.0
        frequencies.append(freq)
    
    # Add results to dataframe
    df_result = df.copy()
    df_result['zero_crossing_detected'] = zero_crossings
    df_result['period_ns'] = periods_ns
    df_result['frequency_hz'] = frequencies
    df_result['voltage_sign'] = voltage_signs
    
    # Extract actual zero-crossing timestamps
    crossings_df = df_result[df_result['zero_crossing_detected'] == True].copy()
    if len(crossings_df) > 0:
        crossings_df['zero_crossing_time_s'] = crossings_df['time_s']
        crossings_df['period_ms'] = crossings_df['period_ns'] / 1e6
    
    print(f"Detected {len(crossings_df)} zero-crossings")
    if len(crossings_df) > 0:
        avg_freq = crossings_df['frequency_hz'].iloc[-10:].mean()
        print(f"   Average frequency: {avg_freq:.3f} Hz")
        print(f"   Frequency range: {crossings_df['frequency_hz'].min():.3f} - {crossings_df['frequency_hz'].max():.3f} Hz")
    
    return df_result, crossings_df


def predict_next_zero_crossings(crossings_df: pd.DataFrame, prediction_count: int = 5) -> pd.DataFrame:
    """
    Predict next zero-crossings based on TwinCAT algorithm
    """
    if len(crossings_df) < 2:
        return pd.DataFrame()
    
    # Use last average period for prediction
    last_period_ns = crossings_df['period_ns'].iloc[-1]
    last_crossing_time_ns = crossings_df['time_s'].iloc[-1] * 1e9
    last_frequency = crossings_df['frequency_hz'].iloc[-1]
    
    # Generate predictions
    predictions = []
    for i in range(1, prediction_count + 1):
        pred_time_ns = last_crossing_time_ns + i * last_period_ns
        pred_time_s = pred_time_ns / 1e9
        
        predictions.append({
            'prediction_index': i,
            'predicted_time_s': pred_time_s,
            'predicted_time_ns': int(pred_time_ns),
            'period_ns': last_period_ns,
            'frequency_hz': last_frequency,
            'voltage_sign': (i % 2) == 1
        })
    
    return pd.DataFrame(predictions)


def create_zero_crossing_analysis_plots(df: pd.DataFrame, crossings_df: pd.DataFrame, 
                                       predictions_df: pd.DataFrame) -> go.Figure:
    """
    Create comprehensive zero-crossing analysis plots
    """
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=[
            "Filtered Signal with Zero-Crossings Detection",
            "Frequency Measurement Over Time",
            "Zero-Crossing Period Analysis"
        ],
        vertical_spacing=0.08
    )
    
    # Plot 1: Signal with zero-crossings
    fig.add_trace(
        go.Scatter(x=df['time_s'], y=df['compensated_signal'], 
                  name='Filtered Signal', line=dict(color='blue', width=1.5)),
        row=1, col=1
    )
    
    # Mark zero-crossings
    if len(crossings_df) > 0:
        fig.add_trace(
            go.Scatter(x=crossings_df['time_s'], y=crossings_df['compensated_signal'],
                      mode='markers', name='Zero Crossings', 
                      marker=dict(color='red', size=8, symbol='x')),
            row=1, col=1
        )
    
    # Add predicted zero-crossings
    if len(predictions_df) > 0:
        fig.add_trace(
            go.Scatter(x=predictions_df['predicted_time_s'], 
                      y=np.zeros(len(predictions_df)),
                      mode='markers', name='Predicted Crossings',
                      marker=dict(color='orange', size=10, symbol='diamond')),
            row=1, col=1
        )
    
    # Plot 2: Frequency over time
    if len(crossings_df) > 0:
        fig.add_trace(
            go.Scatter(x=crossings_df['time_s'], y=crossings_df['frequency_hz'],
                      mode='lines+markers', name='Measured Frequency',
                      line=dict(color='green', width=2)),
            row=2, col=1
        )
        
        # Add 50Hz reference line
        fig.add_hline(y=50.0, line_dash="dash", line_color="gray", 
                     annotation_text="50Hz Reference", row=2, col=1)
    
    # Plot 3: Period analysis
    if len(crossings_df) > 0:
        fig.add_trace(
            go.Scatter(x=crossings_df['time_s'], y=crossings_df['period_ms'],
                      mode='lines+markers', name='Period (ms)',
                      line=dict(color='purple', width=2)),
            row=3, col=1
        )
        
        # Add 20ms reference line (50Hz period)
        fig.add_hline(y=20.0, line_dash="dash", line_color="gray", 
                     annotation_text="20ms (50Hz)", row=3, col=1)
    
    # Update layout
    fig.update_layout(
        title='TwinCAT Zero-Crossing Detection Analysis<br>' +
              '<sub>Replicating FB_EL3783_LxLy Zero-Crossing and Frequency Detection</sub>',
        height=1000,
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
    Main function to analyze zero-crossings on filtered FIR results
    """
    print("TwinCAT Zero-Crossing Analysis")
    print("=" * 50)
    
    # Load filtered results
    try:
        df = pd.read_csv("fir_filtered_results.csv")
        print(f"Loaded {len(df)} filtered samples")
    except FileNotFoundError:
        print("Error: Run fir_filter_analysis.py first to generate filtered results!")
        return
    
    # Analyze zero-crossings using TwinCAT algorithm
    df_with_crossings, crossings_df = analyze_zero_crossings(df, 'compensated_signal')
    
    if len(crossings_df) == 0:
        print("Warning: No zero-crossings detected!")
        return
    
    # Predict next zero-crossings
    predictions_df = predict_next_zero_crossings(crossings_df, 5)
    print(f"Generated {len(predictions_df)} zero-crossing predictions")
    
    # Create analysis plots
    fig = create_zero_crossing_analysis_plots(df_with_crossings, crossings_df, predictions_df)
    
    # Save results
    output_html = "twincat_zero_crossing_analysis.html"
    fig.write_html(output_html)
    print(f"Analysis plots saved as: {output_html}")
    
    # Save detailed results
    output_csv = "zero_crossing_analysis_results.csv"
    df_with_crossings.to_csv(output_csv, index=False, float_format='%.8f')
    print(f"Detailed results saved as: {output_csv}")
    
    # Save zero-crossing summary
    if len(crossings_df) > 0:
        crossing_summary = "zero_crossing_summary.csv"
        crossings_df.to_csv(crossing_summary, index=False, float_format='%.8f')
        print(f"Zero-crossing summary saved as: {crossing_summary}")
    
    # Print summary statistics
    print(f"\nZero-Crossing Analysis Summary:")
    print(f"   Total zero-crossings detected: {len(crossings_df)}")
    if len(crossings_df) > 0:
        print(f"   Average frequency: {crossings_df['frequency_hz'].iloc[-5:].mean():.3f} Hz")
        print(f"   Frequency stability: ±{crossings_df['frequency_hz'].iloc[-5:].std():.3f} Hz")
        print(f"   Average period: {crossings_df['period_ms'].iloc[-5:].mean():.3f} ms")
        
        if len(predictions_df) > 0:
            next_crossing = predictions_df.iloc[0]
            print(f"   Next predicted zero-crossing: {next_crossing['predicted_time_s']:.6f} s")
            print(f"   Predicted frequency: {next_crossing['frequency_hz']:.3f} Hz")


if __name__ == "__main__":
    main()