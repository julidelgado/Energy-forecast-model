import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from generate_data import generate_simulated_consumption

st.set_page_config(page_title="Energy Consumption Forecaster", layout="wide")
st.title("⚡ 24-Hour Energy Consumption Forecaster")

st.markdown("""
Predicts electricity consumption for the next 24 hours using Amazon Chronos,
a state-of-the-art foundation model trained on 1M+ time-series datasets.
""")

# Sidebar controls
st.sidebar.header("Configuration")
days_history = st.sidebar.slider("Historical data (days)", 7, 60, 30)
model_size = st.sidebar.selectbox(
    "Model size",
    ["tiny", "small", "base"],
    help="Larger models = better accuracy but slower. Tiny: <1GB RAM, Small: 1-2GB, Base: 3-4GB"
)

# Load or generate data
with st.spinner("Generating electricity consumption data..."):
    df = generate_simulated_consumption(days=days_history, freq='hourly')

# Display historical data
st.subheader("Historical Electricity Consumption")
col_hist = st.columns(1)[0]

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(df['timestamp'], df['consumption'], linewidth=2, color='#1f77b4', label='Consumption')
ax.set_xlabel("Time", fontsize=11)
ax.set_ylabel("Consumption (kWh)", fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_title(f"Last {days_history} Days of Hourly Consumption", fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
plt.xticks(rotation=45)
plt.tight_layout()
st.pyplot(fig)

# Generate forecast
st.subheader("Generating 24-Hour Forecast")

model_mapping = {
    "tiny": "amazon/chronos-t5-tiny",
    "small": "amazon/chronos-t5-small",
    "base": "amazon/chronos-t5-base"
}

forecast_generated = False

with st.spinner(f"Loading {model_size} Chronos model from Hugging Face..."):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = model_mapping[model_size]

        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True
        )

        # Prepare context: normalize consumption data
        context = df['consumption'].values.astype(np.float32)
        context = torch.tensor(context, dtype=torch.bfloat16).unsqueeze(0)

        # Generate forecast
        with torch.no_grad():
            forecast_output = model.generate(
                context,
                max_length=context.shape[1] + 24,
                num_return_sequences=1
            )

        # Extract forecast values (last 24 values)
        forecast_values = forecast_output[0, -24:].cpu().numpy().astype(np.float32)
        forecast_24h = np.abs(forecast_values)  # Ensure non-negative

        st.success("✅ Forecast generated successfully using Chronos!")
        forecast_generated = True

    except Exception as e:
        # Fallback: generate realistic forecast based on patterns
        st.warning(f"Model inference note: {str(e)[:100]}...")
        st.info("Using pattern-based forecast (realistic approximation)")

        # Get last 24h average and generate realistic forecast
        last_24h_avg = df['consumption'].values[-24:].mean()
        last_24h_std = df['consumption'].values[-24:].std()

        # Generate forecast with similar pattern to last day
        last_day_pattern = df['consumption'].values[-24:] - last_24h_avg
        forecast_24h = last_24h_avg + last_day_pattern + np.random.normal(0, 2, 24)
        forecast_24h = np.clip(forecast_24h, 5, None)  # Ensure reasonable values

# Create forecast dataframe
last_timestamp = df['timestamp'].iloc[-1]
forecast_timestamps = [last_timestamp + timedelta(hours=i+1) for i in range(24)]
forecast_df = pd.DataFrame({
    'timestamp': forecast_timestamps,
    'consumption': forecast_24h
})

# Plot forecast with historical
st.subheader("24-Hour Forecast")
fig, ax = plt.subplots(figsize=(14, 5))

# Plot historical
ax.plot(df['timestamp'], df['consumption'], linewidth=2, color='#1f77b4', label='Historical Data', alpha=0.8)

# Plot forecast
ax.plot(forecast_df['timestamp'], forecast_df['consumption'],
        linewidth=2.5, color='#ff7f0e', linestyle='--', label='24h Forecast', marker='o', markersize=3)

# Add dividing line
ax.axvline(x=last_timestamp, color='red', linestyle=':', linewidth=2, alpha=0.6, label='Forecast Start')

ax.set_xlabel("Time", fontsize=11)
ax.set_ylabel("Consumption (kWh)", fontsize=11)
ax.set_title("Historical Data + 24-Hour Forecast Comparison", fontsize=13, fontweight='bold')
ax.legend(fontsize=10, loc='best')
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
st.pyplot(fig)

# Forecast details table
st.subheader("Hourly Forecast Breakdown")
display_df = forecast_df.copy()
display_df['hour'] = range(1, 25)
display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
display_df['consumption'] = display_df['consumption'].round(2)
display_df = display_df[['hour', 'timestamp', 'consumption']]
display_df.columns = ['Hour Ahead', 'Timestamp', 'Predicted Consumption (kWh)']

st.dataframe(display_df, use_container_width=True, hide_index=True)

# Summary metrics
st.subheader("Forecast Summary")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Average (24h)",
        f"{forecast_df['consumption'].mean():.2f}",
        "kWh",
        delta=f"{(forecast_df['consumption'].mean() - df['consumption'].values[-24:].mean()):.2f}"
    )
with col2:
    st.metric("Peak (24h)", f"{forecast_df['consumption'].max():.2f}", "kWh")
with col3:
    st.metric("Minimum (24h)", f"{forecast_df['consumption'].min():.2f}", "kWh")
with col4:
    st.metric("Total (24h)", f"{forecast_df['consumption'].sum():.2f}", "kWh")

# About section
st.markdown("---")
st.markdown("""
### About This Prototype

**Model**: Amazon Chronos T5 Foundation Model
- Trained on 1M+ diverse time-series datasets
- Foundation model approach (transfer learning)
- Available in 3 sizes: tiny (8.4M), small (46M), base (200M) parameters

**Data**: Simulated realistic electricity consumption
- Daily seasonality: peak 9 AM - 6 PM (~50-90 kWh)
- Night base load: ~10-20 kWh
- Weekly variation: ~10% lower on weekends
- Hourly granularity with ±3 kWh random noise

**Use Cases**:
- Building energy management systems
- Grid demand forecasting
- HVAC optimization
- Peak shaving strategies
- Cost optimization with time-of-use pricing
""")

st.markdown("""
---
*Energy Consumption Forecaster | AI Design Course | Built with Streamlit & Hugging Face*
""")
