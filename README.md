<div align="center">

# 🧱 TimeFlow, hardened

### The forecasting app after real course data broke it: it now tells you what it changed in your data

<img src="https://img.shields.io/badge/FastAPI-engine-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI engine"> <img src="https://img.shields.io/badge/statsmodels-ETS%2C%20ARIMA-1F2937?style=for-the-badge" alt="statsmodels ETS, ARIMA"> <img src="https://img.shields.io/badge/NewsAPI-optional-F59E0B?style=for-the-badge" alt="NewsAPI optional"> <img src="https://img.shields.io/badge/Anthropic%20API-optional%20insight-D97757?style=for-the-badge&logo=anthropic&logoColor=white" alt="Anthropic API optional insight">

[Journey](docs/JOURNEY.md) &nbsp;|&nbsp; [v1](https://github.com/chaechae618/timeflow-app) &nbsp;|&nbsp; [v2](https://github.com/chaechae618/timeflow-v2)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| On real FRED and fab data, v1 dropped rows with gaps and then reported "no missing values" | Gap counting on the original upload, raw ACF, a short-series fallback, and optional news and LLM panels kept outside the forecast | Same forecasting core as v1: MASE **0.968**, wins **13 of 15**<br>Gaps are now counted, but the report still mislabels how they are handled |

| | |
|---|---|
| Context | Hongik University, Time Series Analysis course, assignment 1 (forecasting web app), April 12 to 17, 2026 |
| My role | Everything: engine, API, front end |
| Stack | FastAPI, statsmodels, scikit-learn, Chart.js; NewsAPI and the Anthropic API for the optional panels |

## 📌 Overview

The second of three versions of TimeFlow, a web app that turns one uploaded CSV into a forecast without modelling knowledge.
This version kept the forecasting core of [timeflow-app](https://github.com/chaechae618/timeflow-app) (ETS, ARIMA and a lag-feature random forest blended by out-of-sample error) and rebuilt everything around it for messy real uploads: honest gap counts, an ACF of the raw data, and two optional panels (related news and an LLM explanation of the forecast).
The submitted version is [timeflow-v2](https://github.com/chaechae618/timeflow-v2).

On the hold-out test over five public series this version scores **mean MASE 0.968 against 1.521 for seasonal naive, 13 of 15 wins**, identical to v1, which confirms the forecasting core did not change.

## 💡 Why this exists

> 🕳️ *The upload had empty months. The report said: "No missing values." The rows had been dropped before anyone counted them.*

The first version worked on clean demo files. The course's domain data (FRED semiconductor and production indices, an Intel fab dataset) had gaps and irregular dates, and v1 quietly removed the problem rows before diagnosing.

A tool for non-specialists has to be most careful exactly there. **It should tell the user what it changed in their data before showing a forecast.**

**The question:** can the app be honest about messy data without changing the forecast that already worked?

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    U(["📄 CSV upload"]):::input --> GAP["🕳️ Count gaps on the original"]:::warn
    GAP --> DR["🧹 Drop empty rows<br/>diagnose frequency, season"]:::rule
    DR --> ACF["📈 Raw ACF and STL"]:::rule
    DR --> MD["🤖 ETS, ARIMA, random forest<br/>forest skipped under 50 points"]:::ai
    MD --> EN["⚖️ Weighted ensemble"]:::ai
    ACF & EN --> DB["📊 Dashboard"]:::out
    DB -.->|"optional"| NW["📰 /news"]:::store
    DB -.->|"optional"| IN["💬 /insight, LLM explains numbers"]:::store
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| Count missing values on the original upload and pass the count to the diagnosis | Diagnose after dropping rows | Dropping first made the report say the data was complete |
| Name the gap handling in the report | Say nothing | The user should know what was changed in their data. (The label turned out to be wrong; see Evaluation) |
| ACF of the raw series next to the residual ACF | Residual ACF only | Seasonality is visible before any model runs |
| Series under 50 points fall back to ETS and ARIMA only | Always run the random forest | Lag features need enough history; the forest failed on very short files |
| News and LLM commentary as optional endpoints, keys from environment variables | Build them into the forecast | The forecast stays reproducible; the LLM only explains numbers |

## 🚀 Quick start

    pip install -r requirements.txt
    uvicorn main_redesigned_final:app --port 8002

Optional environment variables: `NEWS_API_KEY`, `ANTHROPIC_API_KEY`.

## 📊 Evaluation

> [!WARNING]
> The report names the gap handling "linear interpolation", but the API drops empty rows before the engine runs. The count is now right; the label is not.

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

## 🔭 What came next

[timeflow-v2](https://github.com/chaechae618/timeflow-v2) added a seasonal naive model and MASE in the interface and replaced the random forest with an STL forecast.
Its benchmark mean is worse (1.236); the timeflow-v2 README traces this to the ensemble weighting.

## 🗂️ Repository layout

| Path | Contents |
|---|---|
| `forecast_engine_final.py` | Engine with gap counting, interpolation and raw ACF |
| `main_redesigned_final.py` | FastAPI app with `/forecast`, `/news`, `/insight` |
| `index_redesigned_final.html` | Dashboard |
| `eval/holdout_benchmark.py` | Hold-out benchmark and its result file |
| `docs/JOURNEY.md` | Notes on this version |

## 🧠 What I learned

The most misleading output of v1 was not a forecast but a diagnostic: "no missing values" on data that had them.
Checking that a refactor leaves the numbers unchanged is as useful as checking that a new model improves them.
