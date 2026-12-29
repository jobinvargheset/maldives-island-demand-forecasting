# v1.1.0: corrected accuracy tests

Code, processed data and results, for a study of monthly electricity demand forecasting on Maldivian island grids.

- Every main Diebold-Mariano test now uses one variance estimator with Bartlett weights (script 88, `results/v5`). Adjusted p values for LightGBM against ETS and SARIMA, up to six months ahead, are 0.002 to 0.042. The change was made after the results were known.
- Added the growth figures for other periods (script 94) and the final figures (script 95, `figures/v5`).
- No model was refitted; forecasts and errors are the same as in v1.0.0.
