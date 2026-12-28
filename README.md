# ☁️ CloudCast: AI-Powered Retail Sales Forecasting

*See the future in a different light.*

**Live app:** https://cloudcast-ckumc5pxnzmi4bvmmkxurx.streamlit.app/

CloudCast is a Streamlit dashboard for exploring retail sales and viewing saved forecasting results.

## Features

- **Overview:** key sales metrics, monthly trend and a "sales weather" summary
- **Sales Analytics:** daily, weekly and monthly trends, plus category, region, segment and product breakdowns
- **Forecast Studio:** actual vs predicted sales and the saved forecast (up to 30 days), with CSV download
- **Model Performance:** model comparison by MAE, RMSE, MAPE and WAPE
- **Data Explorer:** search, filter and download the sales data

## Models

ARIMA, SARIMA, Linear Regression, Random Forest, XGBoost and LSTM (TensorFlow/Keras), developed in the project notebook.

The dashboard reads the saved CSV results. It does not train or run models.

## Sales weather rules

The latest 30 days are checked in this order:

| Weather | Rule |
|---|---|
| ⛈️ Stormy | Daily variation is in the highest 15% of all 30-day periods |
| 🌧️ Rainy | Sales fell 10% or more from the previous 30 days |
| ☁️ Cloudy | Sales are 10% or more below the average 30-day total |
| ☀️ Sunny | Sales are 10% or more above average and not falling |
| 🌤️ Partly Cloudy | Everything else |

At least 60 days of data are needed.

## Tech stack

Python, Streamlit, Pandas, NumPy, Plotly, CSS

## Run locally

```bash
git clone https://github.com/Saisruti-Mohanty/cloudcast.git
cd cloudcast
pip install -r requirements.txt
streamlit run app.py
```

## Main files

| File | Purpose |
|---|---|
| `app.py` | Dashboard code |
| `style.css` | Design and layout |
| `Sales-Forcasting-system.ipynb` | Model development |
| `train.csv` | Sales records |
| `daily_sales.csv` | Daily sales totals |
| `model_comparison.csv` | Evaluation metrics |
| `test_predictions_all_models.csv` | Test-period predictions |
| `sales_forecast_next_30_days.csv` | Saved future forecast |

## Author

**Saisruti Mohanty**
[GitHub](https://github.com/Saisruti-Mohanty) · [LinkedIn](https://www.linkedin.com/in/saisruti-mohanty-51956a327)
