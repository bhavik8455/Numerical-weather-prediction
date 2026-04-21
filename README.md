# 🌦️ NWP Weather Prediction Demo

A Data Science Case Study on Weather Prediction using Numerical Weather Prediction (NWP) Models.

## Tech Stack
- **UI**: Streamlit
- **Data**: ERA5 Reanalysis Dataset (CSV)
- **Algorithms**: Linear Regression + Random Forest Regressor
- **Visualizations**: Matplotlib, Seaborn

## Setup

```bash
# 1. Clone / download this project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

## How to Use

1. **Upload** your ERA5 CSV dataset
2. **Select** feature columns and target column (e.g. temperature)
3. **Click** Preprocess & Train Models
4. **View** metrics, charts, and visualizations
5. **Enter** custom values for a live prediction

## Dataset
Download ERA5 weather dataset from Kaggle:
- Search: `ERA5 weather dataset CSV` on kaggle.com
- Recommended columns: temperature, humidity, pressure, wind_speed, precipitation

## Project Structure
```
weather_prediction_demo/
├── app.py                  # Main Streamlit app
├── modules/
│   ├── preprocessing.py    # Data cleaning + train/test split
│   ├── models.py           # LR + RF training and prediction
│   └── visualizations.py  # Charts and plots
├── requirements.txt
└── README.md
```
