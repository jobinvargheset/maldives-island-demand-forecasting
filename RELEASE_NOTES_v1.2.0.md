# v1.2.0: tourist-bed counts corrected

Code, processed data and results, for a study of monthly electricity demand forecasting on Maldivian island grids. **Please use this version instead of 1.0.0 and 1.1.0.**

- **Error corrected.** The tourist beds of seven outer islands at the end of 2024 were wrongly set to zero (script 100).
- **Refitted.** All LightGBM and ridge models that use these counts were refitted (script 101). ETS and SARIMA forecasts do not use them and are unchanged.
- **Weaker evidence.** Simple methods still have lower errors than LightGBM up to six months ahead. After adjustment, three of the six differences are significant; version 1.1.0 reported six. The variance rule of the tests also changed (autocovariances divided by n).
- **Growth and beds.** A link between demand growth and new tourist beds is possible but not established; it depends on the end year and on one small island.
- **Added.** Scripts 100 to 108, `results/v6` with four checks, and `figures/v6`.
