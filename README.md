# US Microbusiness Spatial Analysis (2019–2022)

Spatial and temporal analysis of microbusiness density across US counties (2019–2022), exploring spatial autocorrelation (Global Moran's I, LISA) and relationships with socioeconomic factors.

## Research Questions
- How has microbusiness density evolved geographically across US counties between 2019 and 2022?
- Where do spatial clusters of high and low microbusiness density emerge?
- Which socioeconomic factors are associated with microbusiness density?

## Datasets
- **Microbusiness data** (`train.csv`): County-level microbusiness density and active microbusiness counts (2019–2022).
- **Census socioeconomic data** (`census_starter.xlsx`): Broadband access, college education, foreign-born population, IT workforce, median household income (2019–2021).
- **County boundaries** (`us-county-boundaries`): US county shapefile merged via FIPS (`cfips`).

## Methods
- Data cleaning and merging via `cfips`
- Geographic integration using county shapefiles
- Global Moran's I (state level and within-state county level)
- Local Indicators of Spatial Association (LISA)
- Correlation analysis with socioeconomic indicators

## Project Structure
- `Analysis.ipynb` — Main analysis notebook
- `app.py` — Streamlit interactive dashboard
- `processed_data/` — Precomputed spatial statistics and summary outputs
- `data/` — Raw and census datasets
- `requirements.txt` — Python dependencies

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
