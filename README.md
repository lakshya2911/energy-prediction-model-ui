# ⚡ Appliance Energy Predictor

An interactive Streamlit app that predicts household appliance energy use (in Wh) from weather, lighting and time of day, using Random Forest or Linear Regression.

## Features
- Sidebar sliders for windspeed, visibility, lights energy, hour of day, average temperature and average humidity
- Switch between **Random Forest** and **Linear Regression**
- Live prediction with a gauge, comparison to the dataset average, R² and MAE
- 24-hour "what-if" curve showing when usage peaks
- Feature impact chart and a data explorer

## Dataset
[Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) (UCI Machine Learning Repository), saved as `energydata_complete.csv`. Licensed CC BY 4.0.

Features used: `Windspeed`, `Visibility`, `lights`, hour extracted from `Date`, mean of `T1–T9` (average temperature) and mean of `RH_1–RH_9` (average humidity). Target: `Appliances`.

## Run locally
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run energy_model_ui.py
```
The app opens at http://localhost:8501.

## Project structure
```
├── energy_model_ui.py        # Streamlit app
├── energydata_complete.csv   # dataset
├── requirements.txt
├── .gitignore
└── README.md
```

## Model details
- 80/20 train/test split, `random_state=42`
- Random Forest: 100 trees
- Metrics (R², MAE) are computed on the held-out test set and shown in the app

## License
MIT (add a LICENSE file if you want to publish under it).
