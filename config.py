from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "output"

# Входные файлы 
TARGET_SKINS_FILE = RAW_DATA_DIR / "items_200_names.txt"
SKINSBACK_PRICES_FILE = RAW_DATA_DIR / "items_200_skinsback_2026-11-30_1239UTC.csv"
PRICES_FILE = RAW_DATA_DIR / "items_prices.json"
HISTORY_FILE = RAW_DATA_DIR / "items_prices_history.json"
METAS_FILE = RAW_DATA_DIR / "items_metas.json"

# Файл с временной меткой - когда был сделан последний запрос к API
FETCH_META_FILE = PROCESSED_DATA_DIR / "fetch_meta.json"

# Промежуточные отфильтрованные файлы 
PRICES_200_FILE = PROCESSED_DATA_DIR / "items_prices_200.json"
HISTORY_200_FILE = PROCESSED_DATA_DIR / "items_prices_history_200.json"
METAS_200_FILE = PROCESSED_DATA_DIR / "items_metas_200.json"

# Выходные файлы
RESULT_DETAILED_FILE = OUTPUT_DIR / "optimal_portfolio.csv"
RESULT_AGGREGATED_FILE = OUTPUT_DIR / "optimal_portfolio_aggregated.csv"
CUSTOM_PRICES_FILE = OUTPUT_DIR / "custom_prices_top3.csv"

# Параметры API и модели
API_BASE_URL = "https://api.pricempire.com/v4/paid"
APP_ID = 730
HISTORY_DAYS = 30
BUDGET_USD = 20_000.0

# Параметры модели спроса и оценки прибыли
PRICE_DIVISOR = 100.0        # 100.0 если цены в /items/prices в центах, 1.0 если в USD 
TARGET_MARKUP = 1.05         # s_i = 1.05 * Skinsback
UNSOLD_DISCOUNT = 0.15       # уценка 15% на непроданное
ALPHA_SELL_THROUGH = 0.10    # доля выкупа текущего предложения за 10 дней
WEIGHT_LISTINGS = 0.90
WEIGHT_STEAM = 0.10
HISTORY_WINDOW_DAYS = 30

FETCH_FROM_API = True  # True — качать свежие данные с API; False — брать из локальных JSON