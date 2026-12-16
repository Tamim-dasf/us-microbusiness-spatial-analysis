# Data

This folder contains the datasets used in the project.

## Files Used in This Study

- **`train.csv`**: County-level microbusiness data (2019–2022), including microbusiness density, active microbusiness counts, state/county FIPS (`cfips`), county and state names, and dates. This is the main dataset used for the spatial and temporal analysis.
- **`census_starter.xlsx`** (or `.csv`): County-level socioeconomic indicators (2019–2021) from the US Census Bureau (ACS), including broadband access, college education, foreign-born population, IT workforce, and median household income. Merged with `train.csv` using `cfips`.
- **`test.csv`**: Metadata for 2023 submission rows. Not used in this study, but included for anyone interested in extending the project to a predictive modeling task.

## County Boundaries (Not Included)

The county boundary shapefile (`us-county-boundaries`) is excluded from this repository because the `.shp` file exceeds GitHub's 100 MB file size limit.

To reproduce the spatial analysis:
1. Download US county boundary shapefiles from the US Census Bureau TIGER/Line:
   https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html
2. Place the extracted shapefile folder at the repository root as `us-county-boundaries/`.
3. Run `Analysis.ipynb`.

## Notes
- Population figures used to calculate microbusiness density are lagged by two years by the U.S. Census Bureau.
- Large intermediate Parquet files (`annual_county_data.parquet`, `annual_lisa.parquet`) are not included and can be regenerated via `Analysis.ipynb`.
