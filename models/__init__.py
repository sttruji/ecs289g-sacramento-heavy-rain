# Import XGBoost before the PyTorch models: on macOS the reverse order crashes on clashing OpenMP runtimes.
from models.xgboost_model import XGBoost
from models.climatology import Climatology
from models.gat import GAT
from models.gru import GRU
from models.hrrr import HRRR
from models.logistic_regression import LogisticRegression
from models.persistence import Persistence
from models.random_forest import RandomForest
from models.vae import VAE
from models.seed_average import SeedAverage
