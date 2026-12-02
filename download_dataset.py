
import pandas as pd
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset URL
url = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/"
    "data/Telco-Customer-Churn.csv"
)

# Download dataset
df = pd.read_csv(url)

# Save inside data folder
data_path = BASE_DIR / "data" / "Telco-Customer-Churn.csv"

df.to_csv(data_path, index=False)

print("Dataset downloaded successfully!")
print("Dataset shape:", df.shape)
print("Saved location:", data_path)
