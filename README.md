# Smart Agri Assistant

Smart Agri Assistant is a research-driven Flask application for Indian agriculture. It combines crop recommendation, disease detection, and explainable AI to help farmers make better decisions.

## Features

- Crop and soil-based recommendation engine
- Image-based disease detection and diagnosis
- Explainable AI insights for recommendation transparency
- Interactive Flask dashboard with soil and weather visualizations
- Configurable weather integration via OpenWeatherMap

## Tech stack

- Python 3.12+
- Flask
- Scikit-learn, XGBoost, TensorFlow / Keras
- Pandas, NumPy
- SHAP / LIME (explainability)
- HTML, CSS, JavaScript

## Repository structure

- `app/` - Flask application code, templates, and static assets
- `src/` - Core prediction, advisor, and weather logic
- `data/` - Project data and metadata
- `models/` - Model artifacts and weights (ignored when large)
- `notebooks/` - Research notebooks and experiments
- `reports/` - Generated reports and analytics
- `scripts/` - Utilities and preprocessing scripts
- `.env.example` - Environment variable template
- `requirements.txt` - Python dependencies
- `README.md` - Project overview and setup instructions

## Setup

1. Clone the repository:

```bash
git clone https://github.com/SwapnilDamale/Smart-agri-assistant.git
cd Smart_Agri_Assistant-main
```

2. Create and activate a Python virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create the environment file:

```bash
copy .env.example .env
```

5. Update `.env` with your API keys:

- `OPENWEATHER_API_KEY`
- `FLASK_SECRET_KEY`

6. Run the application:

```bash
python app/app.py
```

The app starts on `http://127.0.0.1:5000/` by default.

## Notes

- This project is research-oriented; model artifacts and raw data are excluded from Git history by default.
- Use `pip install -r requirements.txt` to reproduce the environment.

## License

MIT License
