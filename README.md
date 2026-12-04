# Explainable Rainfall AI V3 — Live Weather + Station Map

V3 is a separate project. Keep V1 and V2 folders unchanged.

## V3 design
- Live/current weather conditions and 7-day provider forecast from Open-Meteo.
- Interactive map of all 9 rainfall stations using the latitude/longitude already supplied in the rainfall dataset.
- Weather-model current conditions and provider forecasts are explicitly distinguished from the AI model's predictions.
- Historical forecast archive download pipeline to construct meteorological model training inputs.
- CPU-oriented encoder/decoder Transformer design with two output heads: rain occurrence probability and conditional rainfall amount.
- Existing V2 source datasets, IMD tables, audit summaries and station crosswalk candidates are preserved.

## Important model-data design
V2 was trained on rainfall history and calendar variables only. It must not be given new meteorological variables at inference without retraining.
V3's preparation script retrieves the Open-Meteo Historical Forecast archive (available from around 2022) for each rainfall station coordinate and joins it by station ID/date to the supplied observed rainfall labels. This is a gridded weather-model archive, not a physical station sensor record. The station rainfall labels remain from the supplied dataset.
The historical forecast archive is shorter than the 1991–2024 rainfall record. The V3 training sample will therefore be smaller than V2. Review its validation metrics and sample coverage before research claims.
The IMD weather station crosswalk file remains candidate-only and is not used for joining; correlation does not establish station identity.

## Windows setup
1. Extract the V3 ZIP into a new folder. Do not overwrite V2.
2. Double-click `setup.bat`.
3. Double-click `train.bat` to download archived weather forecasts and train the V3 model.
4. Double-click `run.bat` to open the dashboard.
5. The station map and live weather tabs can run even before training. The AI forecast tab requires a trained V3 checkpoint.

Python 3.13 64-bit may work if a compatible PyTorch CPU wheel is available. If PyTorch installation fails, use Python 3.12 64-bit; do not change or delete V2.

## Manual commands
```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m src.prepare_training_data
python -m src.train --epochs 10
python -m streamlit run src/app.py
```

## Data sources and attribution
- User-provided daily rainfall dataset: observed rainfall labels and station coordinates.
- Open-Meteo Forecast API: live/current model conditions and forecast values.
- Open-Meteo Historical Forecast API: archived forecast covariates used by the V3 training pipeline. Historical forecast archive coverage starts around 2022.
- Open-Meteo API documentation: https://open-meteo.com/en/docs
- Historical Forecast API documentation: https://open-meteo.com/en/docs/historical-forecast-api

Check the provider's current terms, attribution requirements, rate limits and commercial-use terms before deployment.

## Current release limitations
- This package includes the live weather dashboard, station map, historical forecast downloader, V3 model architecture and training pipeline.
- The AI forecast tab builds a 30-day history tensor from recent Open-Meteo daily precipitation and meteorological covariates, and a 7-day future tensor from Open-Meteo forecast covariates. It then runs the trained V3 encoder-decoder model and reports probability, conditional amount, expected amount and Integrated Gradients. Training uses archived forecast covariates and station-gauge rainfall targets. Because the historical input precipitation is a gridded provider estimate at inference while labels are station gauge values, validate this source transition carefully.
- The historical forecast archive may not provide complete daily records for every station/date; training filters incomplete windows. The archive begins around 2022, so the training period is shorter than the 1991–2024 station rainfall record.
- V3 model architecture and code have passed syntax checks only; model training and end-to-end API tests must be run on the user's laptop.
- Weather API current conditions are weather-model estimates, not local rain-gauge measurements.
- No official IMD warning or emergency alert is generated.
