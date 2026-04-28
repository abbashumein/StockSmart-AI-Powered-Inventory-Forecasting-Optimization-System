# StockSmart-AI-Powered-Inventory-Forecasting-Optimization-System

Built a production-ready demand forecasting system that predicts monthly sales and generates actionable inventory decisions.

The system combines time-series forecasting (Prophet), baseline benchmarking, and inventory optimization logic, exposed through a FastAPI service for real-world usage.

Designed to simulate how retail businesses optimize stock levels and reduce overstock/stockouts using data-driven decisions.

⚙️ Features

- 📊 Time-series forecasting using Prophet
- 📉 Baseline vs ML model comparison (MAE, MAPE)
- 📦 Inventory optimization (safety stock, reorder point)
- ⚡ FastAPI REST API for real-time predictions
- 💾 Model persistence using joblib
- 🧹 Data cleaning & anomaly handling (real-world dataset)

🧪 Results
  
- Reduced forecast error by ~40–44% (MAPE improvement over baseline)
- Identified high-zero-sales items and removed noise
- Generated actionable reorder policies for top categories (Beer, Wine, Liquor)
- Built system handling ~300K+ real-world records

 🏗️ Architecture

 Client → FastAPI → Forecast Service → Inventory Engine → Response JSON

📦 API 

GET /forecast/BEER

Response:
{
  "mae": 17940.33,
  "mape": 10.01,
  "inventory_policy": {
    "avg_monthly_demand": 24479.11,
    "safety_stock": 6506.4,
    "reorder_point": 30985.5
  }
}


🐳 Docker

docker build -t stocksmart .
docker run -p 8000:8000 stocksmart

Deployment

- Containerized using Docker
- Deployable on AWS EC2 (Free Tier)
- API accessible via public endpoint
- Designed for scalable inference



