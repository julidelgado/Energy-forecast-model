# Quick Start Guide

Get the Energy Forecaster running in 5 minutes.

## Prerequisites

- Python 3.8 or higher (check: `python --version`)
- 4GB RAM minimum
- 30 seconds of internet (downloads ~1GB model on first run)

## 1. Setup (2 minutes)

```bash
# Navigate to project directory
cd energy-forecast

# Create virtual environment (recommended)
python -m venv venv

# Activate it:
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 2. Run (30 seconds)

```bash
streamlit run app.py
```

This opens `http://localhost:8501` in your browser automatically.

## 3. Interact

- **Sidebar**: Select model size and data range
- **Charts**: Hover for details
- **Table**: Scroll for hourly predictions
- **Metrics**: See summary statistics

## 4. First Run

⏳ First time takes 30-60 seconds (downloads the model)
⚡ Subsequent runs are faster (model cached)

## Expected Output

You should see:
1. Historical consumption chart (30 days by default)
2. Model loading message
3. 24-hour forecast chart
4. Hourly prediction table
5. Summary metrics

## Troubleshooting

### "Module not found" error
```bash
# Make sure you activated virtual environment:
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Reinstall requirements:
pip install -r requirements.txt
```

### Slow inference (>1 minute)
- Try the "tiny" model (fastest)
- First run is slowest (caching)
- Close other applications to free RAM

### "Out of memory" error
- Use "tiny" model instead of "small"/"base"
- Reduce historical data range to 7-14 days

### Port 8501 already in use
```bash
streamlit run app.py --logger.level=debug --server.port 8502
```

## Next Steps

### To Deploy (5 minutes)

1. **Create GitHub repo**
   ```bash
   git remote add origin https://github.com/YOUR_USER/energy-forecast.git
   git branch -M main
   git push -u origin main
   ```

2. **Deploy to Streamlit Cloud**
   - Go to https://share.streamlit.io/
   - Click "New app"
   - Select your repository
   - Live URL is instant!

### To Use Real Data

Replace `generate_data.py` with:
```python
import pandas as pd

# Load your CSV
df = pd.read_csv('your_data.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
```

Then in `app.py`, change:
```python
df = generate_simulated_consumption(...)  # Remove this
df = pd.read_csv('your_data.csv')  # Add this
```

### To Add Weather Data

In `generate_data.py`:
```python
df['temperature'] = weather_data['temp']
df['humidity'] = weather_data['humidity']
```

Then pass to model:
```python
context = torch.tensor([df['consumption'], df['temperature'], ...])
```

## Commands Reference

```bash
# List what's installed
pip list

# Update a package
pip install --upgrade streamlit

# Deactivate environment
deactivate

# Remove environment (if needed)
rm -r venv  # macOS/Linux
rmdir /s venv  # Windows
```

## Performance Tips

- **Use "tiny" model** for fast demos
- **Use "small" model** for better accuracy (1-2 second inference)
- **Use "base" model** for production (needs 3-4GB RAM)
- **Reduce history** to 7-14 days for faster loading
- **Cache models** in first run, reuse afterward

## Support

- **Streamlit Issues**: https://github.com/streamlit/streamlit/issues
- **Chronos Model**: https://huggingface.co/amazon/chronos-t5-tiny
- **Python Help**: https://docs.python.org/3/

## File Structure

```
energy-forecast/
├── app.py                    ← Run this file
├── generate_data.py          ← Data generation
├── requirements.txt          ← Dependencies
├── README.md                 ← Full documentation
├── QUICKSTART.md             ← This file
└── ASSIGNMENT_SUBMISSION.md  ← Assignment details
```

---

**Ready? Run: `streamlit run app.py`**
