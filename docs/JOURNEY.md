# TimeFlow, hardened version: what changed and why

The full story across all three versions is in [timeflow-v2/docs/JOURNEY.md](https://github.com/chaechae618/timeflow-v2/blob/main/docs/JOURNEY.md).

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Domain data test (April 12) | Does v1 survive real uploads? | Gaps were dropped before diagnosis, so the report claimed complete data | Count gaps on the original file |
| 2. Input handling | How should gaps be reported? | Original null count in the report, method labelled as linear interpolation | Show seasonality before modelling |
| 3. Diagnostics | What should the user see first? | ACF of the raw series beside STL and the residual ACF | Add context for the forecast |
| 4. Optional panels (April 13 to 17) | Can the app explain a forecast? | `/news` and `/insight` endpoints, keys from environment variables | Fix the model set (timeflow-v2) |
| 5. Hold-out benchmark and code review (December 2026) | Did the changes alter the forecasts? | Identical to v1: MASE 0.968, 13 of 15 wins. The interpolation label is wrong: rows are still dropped | Fill gaps on a regular date index before the engine |

## The diagnosis that said the data was complete

The course provided domain data: FRED series such as industrial production and semiconductor output, and an Intel fab dataset.
Uploading them to v1 produced a report of zero missing values on files that clearly had gaps, because the API dropped empty rows before calling the diagnosis.
The engine now accepts the original null count from the API and names the method in the report.
Reviewing the code in December 2026 showed that the name is wrong: the API still drops empty rows before the engine runs, so the neighbour-averaging code in the RevIN step never receives a gap. The count is honest; the method is deletion, not interpolation.

## Short files

The lag-feature random forest needs several seasons of history.
On short uploads it failed, so this version falls back to ETS and ARIMA when the series is too short.

## Explaining the forecast

Two optional panels were added: related news headlines for the series' topic and a short LLM explanation of the trend, seasonality and forecast.
Both read their keys from environment variables and are not needed for the forecast itself.

## Confirming nothing broke

Running the shared hold-out benchmark gives exactly v1's numbers.
That was the goal of this version: change what the user is told, not what the models do.
