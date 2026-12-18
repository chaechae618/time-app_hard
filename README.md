# TimeFlow, hardened version

The second of three versions of TimeFlow, a web app that turns one uploaded CSV into a forecast without modelling knowledge.
This version kept the forecasting core of [timeflow-app](https://github.com/chaechae618/timeflow-app) (ETS, ARIMA and a lag-feature random forest blended by out-of-sample error) and rebuilt everything around it for messy real uploads: honest gap counts, an ACF of the raw data, and two optional panels (related news and an LLM explanation of the forecast).
The submitted version is [timeflow-v2](https://github.com/chaechae618/timeflow-v2).

On the hold-out test over five public series this version scores **mean MASE 0.968 against 1.521 for seasonal naive, 13 of 15 wins**, identical to v1, which confirms the forecasting core did not change.

| | |
|---|---|
| Context | Hongik University, Time Series Analysis course, assignment 1 (forecasting web app), April 12 to 17, 2026 |
| My role | Everything: engine, API, front end |
| Stack | FastAPI, statsmodels, scikit-learn, Chart.js; NewsAPI and the Anthropic API for the optional panels |

## Why this project

The first version worked on clean demo files.
The course's domain data (FRED semiconductor and production indices, an Intel fab dataset) had gaps and irregular dates, and v1 reported "no missing values" because rows were dropped before the diagnosis ran.
A tool for non-specialists has to be most careful exactly there: it should tell the user what it changed in their data before showing a forecast.

## Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| Count missing values on the original upload and pass the count to the diagnosis | Diagnose after dropping rows | Dropping first made the report say the data was complete |
| Name the gap handling in the report | Say nothing | The user should know what was changed in their data. (The label turned out to be wrong; see Evaluation) |
| ACF of the raw series next to the residual ACF | Residual ACF only | Seasonality is visible before any model runs |
| Series under 50 points fall back to ETS and ARIMA only | Always run the random forest | Lag features need enough history; the forest failed on very short files |
| News and LLM commentary as optional endpoints, keys from environment variables | Build them into the forecast | The forecast stays reproducible; the LLM only explains numbers |

## How it works

```mermaid
flowchart LR
    A[CSV upload] --> B[Count original gaps]
    B --> C[Drop empty rows, diagnose frequency and period]
    C --> D[Raw ACF and STL]
    C --> E[ETS, ARIMA, random forest]
    E --> F[Weighted ensemble]
    F --> G[Dashboard]
    G -.optional.-> H["/news (NewsAPI)"]
    G -.optional.-> I["/insight (LLM)"]
```

## Installation and usage

    pip install -r requirements.txt
    uvicorn main_redesigned_final:app --port 8002

Optional environment variables: `NEWS_API_KEY`, `ANTHROPIC_API_KEY`.

## Evaluation

`eval/holdout_benchmark.py` runs this version's `run_pipeline` on five public statsmodels series with the last horizon hidden (three origins each) and scores the ensemble with MASE against the seasonal naive rule.

    python eval/holdout_benchmark.py

| Series | Ensemble MASE | Seasonal naive MASE | Ensemble wins |
|---|---|---|---|
| CO2, monthly | 0.860 | 1.092 | 3/3 |
| El Nino sea surface temperature, monthly | 0.717 | 0.889 | 3/3 |
| US real GDP, quarterly | 0.958 | 1.984 | 2/3 |
| Sunspots, yearly | 1.630 | 2.697 | 3/3 |
| Nile flow, yearly | 0.678 | 0.941 | 2/3 |
| **Mean over 15 forecasts** | **0.968** | **1.521** | **13/15** |

The numbers equal v1's to the last digit.
That is the expected result for a version that changed input handling and reporting but not the models or weights, and it shows the new preprocessing did not harm clean series.
The test series have no gaps, so the value of the gap handling itself is not measured here.

### A label that does not match the code

The report names the gap handling "linear interpolation", and the engine's RevIN step can fill gaps with the average of their neighbours.
But the API drops empty rows (`dropna`) before calling the engine, so that code never sees a gap.
What actually happens is deletion: in a monthly series with one missing month, every later value moves one period earlier and the seasonal pattern shifts.
The count of missing values is now correct; the method label is not. Filling gaps on a regular date index before the engine runs is the fix.

## What came next

[timeflow-v2](https://github.com/chaechae618/timeflow-v2) added a seasonal naive model and MASE in the interface and replaced the random forest with an STL forecast.
Its benchmark mean is worse (1.236); the timeflow-v2 README traces this to the ensemble weighting.

## Repository layout

| Path | Contents |
|---|---|
| `forecast_engine_final.py` | Engine with gap counting, interpolation and raw ACF |
| `main_redesigned_final.py` | FastAPI app with `/forecast`, `/news`, `/insight` |
| `index_redesigned_final.html` | Dashboard |
| `eval/holdout_benchmark.py` | Hold-out benchmark and its result file |
| `docs/JOURNEY.md` | Notes on this version |

## What I learned

The most misleading output of v1 was not a forecast but a diagnostic: "no missing values" on data that had them.
Checking that a refactor leaves the numbers unchanged is as useful as checking that a new model improves them.
