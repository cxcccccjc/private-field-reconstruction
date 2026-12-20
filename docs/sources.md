# Data and upstream implementations

## Model code

The neural comparison scripts retrieve the required upstream files at the commits below. [The pin file](../config/pinned_authors.json) records the upstream hashes, line-ending normalization and local hashes. The upstream source files and model weights are distributed separately from this repository.

| Implementation | Upstream commit | Code used by the experiment |
| --- | --- | --- |
| TIME-DMF | [JLUDhhh/Time-DMF](https://github.com/JLUDhhh/Time-DMF/tree/81119ed33ff8b0f4c976b87311a9393db2dec5d4) | Mamba and the time-dependent matrix factorization module |
| TTDI | [fuxiangwan/TTDI](https://github.com/fuxiangwan/TTDI/tree/31e9e689dab00a07ffa1f5dd56ba5edae61118db) | TTDI module and its MIT license |

The adapter in [engine/models/author_models.py](../engine/models/author_models.py) handles the CPU selective-scan implementation, time broadcasting and the singleton-site case. The upstream repositories retain their own terms and copyright notices. The TTDI download includes the license file.

## Reference series

The experiments use the following sources. The numerical archive stores the inputs required for the matching evaluation. The archive and the upstream measurement files are separate from this code distribution.

| Study | Source | Processing |
| --- | --- | --- |
| Traffic volume | John Hogue, [Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B) | Average duplicate measurements and reindex by hour. |
| Air quality | Song Chen, [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G) | Use hourly fine particulate readings from four stations. |
| Indoor air | Luis Candanedo, [Occupancy Detection](https://doi.org/10.24432/C5X01N) | Align carbon dioxide readings to minute timestamps. |
| Transfer | Max Planck Institute for Biogeochemistry, [Jena weather](https://www.bgc-jena.mpg.de/wetter/weather_data.html) | Compute complete hourly means. |
| Transfer | Georges Hébrail and Alice Bérard, [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54) | Compute complete hourly means. |
| Transfer and delayed references | Haoyi Zhou and colleagues, [ETTm1 and ETTm2](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07) | Select oil temperature. The local restore procedure reconstructs the ETTm1 inputs. |
| Rental schedules | Hadi Fanaee-T, [Bike Sharing](https://doi.org/10.24432/C5W894) | Use rental counts and the common hourly temperature. |
| Trip durations | [Capital Bikeshare](https://capitalbikeshare.com/system-data), 2016 and 2017 | Group by recorded start hour and cap individual durations at one hour. |
| Delayed references | Luis Candanedo, [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G) | Use the date and kitchen temperature series. |
| Delayed references | [Divvy](https://divvybikes.com/system-data), 2018 and 2019 | Use start hour and duration, capped at one hour. |

Source-specific conditions are available on the dataset pages and in the [ETT license](https://github.com/zhouhaoyi/ETDataset/blob/1d16c8f4f943005d613b5bc962e9eeb06058cf07/LICENSE), [Capital Bikeshare agreement](https://capitalbikeshare.com/data-license-agreement) and [Divvy agreement](https://divvybikes.com/data-license-agreement). The trip routines process the public downloads locally. No rider identity is required.
