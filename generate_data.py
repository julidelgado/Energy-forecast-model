import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_simulated_consumption(days=30, freq='hourly'):
    """
    Generate realistic simulated electricity consumption data.

    Args:
        days: Number of days of historical data
        freq: 'hourly' or 'daily'

    Returns:
        DataFrame with timestamp and consumption columns
    """
    # Create time index
    if freq == 'hourly':
        periods = days * 24
        freq_str = 'h'
    else:
        periods = days
        freq_str = 'D'

    start_date = datetime.now() - timedelta(days=days)
    time_index = pd.date_range(start=start_date, periods=periods, freq=freq_str)

    # Generate consumption pattern
    consumption = []

    for idx, ts in enumerate(time_index):
        # Base load
        base = 50

        # Daily pattern: peak during day (9-18), low at night
        hour = ts.hour
        daily_component = 40 * (1 + np.sin((hour - 6) * np.pi / 12)) if 6 <= hour <= 18 else 10

        # Weekly pattern: slightly lower on weekends
        weekend_factor = 0.9 if ts.weekday() >= 5 else 1.0

        # Random noise
        noise = np.random.normal(0, 3)

        # Combine
        value = (base + daily_component) * weekend_factor + noise
        consumption.append(max(0, value))  # Ensure non-negative

    df = pd.DataFrame({
        'timestamp': time_index,
        'consumption': consumption
    })

    return df

if __name__ == "__main__":
    # Generate and save sample data
    df = generate_simulated_consumption(days=30, freq='hourly')
    df.to_csv('sample_data.csv', index=False)
    print(f"Generated {len(df)} hourly records")
    print(df.head(10))
