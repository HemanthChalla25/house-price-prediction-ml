# Data

This project uses the **California Housing** dataset (Pace & Barry, 1997), derived from the 1990 US Census.

The dataset is loaded directly through scikit-learn (`sklearn.datasets.fetch_california_housing`), so no manual download is needed. On first run, scikit-learn downloads and caches it on your machine.

| Feature | Meaning |
|---|---|
| `MedInc` | Median income in the block group (in tens of thousands of USD) |
| `HouseAge` | Median house age in the block group |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Block group population |
| `AveOccup` | Average number of household members |
| `Latitude` / `Longitude` | Block group location |

**Target:** `MedHouseVal`, the median house value in units of **$100,000** (so `2.5` means $250,000). Values are capped at 5.0.
