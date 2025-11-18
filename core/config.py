"""
Configuration module for Powerball Insights
Centralized constants, paths, and settings for the entire application
"""
from pathlib import Path
from typing import Final

# ============================================================================
# Application Metadata
# ============================================================================
APP_NAME: Final[str] = "Powerball Insights"
APP_DESCRIPTION: Final[str] = "Statistical analysis and visualization tool for Powerball lottery data"
APP_ICON: Final[str] = "🎯"

# ============================================================================
# Date/Time Configuration
# ============================================================================
# Standard date format used throughout the application (ISO 8601)
STANDARD_DATE_FORMAT: Final[str] = "%Y-%m-%d"
STANDARD_DATETIME_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"
DISPLAY_DATE_FORMAT: Final[str] = "%Y-%m-%d"
TIMESTAMP_FORMAT: Final[str] = "%Y%m%d_%H%M%S"  # For file naming

# Accepted input date formats for parsing (in order of preference)
ACCEPTED_DATE_FORMATS: Final[list[str]] = [
    "%Y-%m-%d",      # ISO 8601 (preferred)
    "%m/%d/%Y",      # US format (legacy support)
    "%d/%m/%Y",      # European format
    "%Y/%m/%d",      # Alternative ISO
    "%m-%d-%Y",      # US with dashes
]

# ============================================================================
# Path Configuration
# ============================================================================
# Base paths
ROOT_DIR: Final[Path] = Path(__file__).parent.parent
DATA_DIR: Final[Path] = ROOT_DIR / "data"
BACKUP_DIR: Final[Path] = DATA_DIR / "backups"
EXPORT_DIR: Final[Path] = DATA_DIR / "exports"
MODEL_DIR: Final[Path] = DATA_DIR / "models"

# Ensure directories exist
for directory in [DATA_DIR, BACKUP_DIR, EXPORT_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Data files
POWERBALL_HISTORY_CSV: Final[Path] = DATA_DIR / "powerball_history.csv"
METADATA_FILE: Final[Path] = DATA_DIR / "_meta.joblib"

# Database files
MODEL_PREDICTIONS_DB: Final[Path] = DATA_DIR / "model_predictions.db"
EXPERIMENT_TRACKER_DB: Final[Path] = DATA_DIR / "experiment_tracker.db"

# Legacy files (for backward compatibility)
PREDICTION_HISTORY_JOBLIB: Final[Path] = DATA_DIR / "prediction_history.joblib"
PREDICTION_MODELS_JOBLIB: Final[Path] = DATA_DIR / "prediction_models.joblib"

# ============================================================================
# Lottery Number Configuration
# ============================================================================
# Powerball number ranges
WHITE_BALL_MIN: Final[int] = 1
WHITE_BALL_MAX: Final[int] = 69
POWERBALL_MIN: Final[int] = 1
POWERBALL_MAX: Final[int] = 26

# Number of balls drawn
WHITE_BALLS_COUNT: Final[int] = 5
TOTAL_NUMBERS: Final[int] = WHITE_BALLS_COUNT + 1  # +1 for powerball

# Column names for lottery data
DRAW_DATE_COLUMN: Final[str] = "draw_date"
WHITE_BALL_COLUMNS: Final[list[str]] = ["n1", "n2", "n3", "n4", "n5"]
POWERBALL_COLUMN: Final[str] = "powerball"
ALL_NUMBER_COLUMNS: Final[list[str]] = WHITE_BALL_COLUMNS + [POWERBALL_COLUMN]

# Standard CSV column order
STANDARD_CSV_COLUMNS: Final[list[str]] = [DRAW_DATE_COLUMN] + ALL_NUMBER_COLUMNS

# ============================================================================
# Machine Learning Configuration
# ============================================================================
# Model settings
DEFAULT_RANDOM_STATE: Final[int] = 42
DEFAULT_TEST_SIZE: Final[float] = 0.2
DEFAULT_CV_FOLDS: Final[int] = 5

# Feature engineering settings
MAX_RECENCY_WINDOW: Final[int] = 100  # Look back up to 100 draws
FREQUENCY_WINDOW: Final[int] = 50     # Calculate frequency over 50 draws

# Prediction settings
DEFAULT_PREDICTIONS_COUNT: Final[int] = 5
MAX_PREDICTIONS_PER_RUN: Final[int] = 20

# Model types available
AVAILABLE_MODELS: Final[list[str]] = [
    "RandomForest",
    "GradientBoosting",
    "Ridge",
    "ElasticNet",
]

# ============================================================================
# UI Configuration
# ============================================================================
# Streamlit page configuration
PAGE_LAYOUT: Final[str] = "wide"
SIDEBAR_STATE: Final[str] = "expanded"

# Display settings
MAX_ROWS_DISPLAY: Final[int] = 100
CHART_HEIGHT: Final[int] = 400
TABLE_PAGE_SIZE: Final[int] = 25

# Color schemes
PRIMARY_COLOR: Final[str] = "#FF6B6B"
SECONDARY_COLOR: Final[str] = "#4ECDC4"
BACKGROUND_COLOR: Final[str] = "#FFFFFF"
ACCENT_COLOR: Final[str] = "#45B7D1"

# ============================================================================
# Data Validation Configuration
# ============================================================================
# Maximum age of data before warning (in days)
DATA_FRESHNESS_WARNING_DAYS: Final[int] = 7

# Minimum number of historical draws for meaningful analysis
MIN_HISTORICAL_DRAWS: Final[int] = 50
RECOMMENDED_HISTORICAL_DRAWS: Final[int] = 200

# Maximum acceptable duplicate draws
MAX_DUPLICATE_DRAWS: Final[int] = 0

# ============================================================================
# API Configuration (Optional Features)
# ============================================================================
# OpenAI settings
OPENAI_MODEL: Final[str] = "gpt-4o"
OPENAI_MAX_TOKENS: Final[int] = 2000
OPENAI_TEMPERATURE: Final[float] = 0.7

# Anthropic settings
ANTHROPIC_MODEL: Final[str] = "claude-3-5-sonnet-20241022"
ANTHROPIC_MAX_TOKENS: Final[int] = 4096

# ============================================================================
# Backup Configuration
# ============================================================================
# Backup settings
MAX_BACKUP_FILES: Final[int] = 10
BACKUP_FILE_PREFIX: Final[str] = "backup_"
AUTO_BACKUP_ENABLED: Final[bool] = True

# ============================================================================
# Logging Configuration
# ============================================================================
LOG_LEVEL: Final[str] = "INFO"
LOG_FORMAT: Final[str] = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# ============================================================================
# Helper Functions
# ============================================================================

def get_config_summary() -> dict:
    """Return a summary of current configuration settings"""
    return {
        "app_name": APP_NAME,
        "date_format": STANDARD_DATE_FORMAT,
        "white_ball_range": f"{WHITE_BALL_MIN}-{WHITE_BALL_MAX}",
        "powerball_range": f"{POWERBALL_MIN}-{POWERBALL_MAX}",
        "data_dir": str(DATA_DIR),
        "database_path": str(MODEL_PREDICTIONS_DB),
    }


def validate_number_ranges(white_balls: list[int], powerball: int) -> tuple[bool, str]:
    """
    Validate that lottery numbers are within acceptable ranges

    Args:
        white_balls: List of white ball numbers
        powerball: Powerball number

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check white balls count
    if len(white_balls) != WHITE_BALLS_COUNT:
        return False, f"Expected {WHITE_BALLS_COUNT} white balls, got {len(white_balls)}"

    # Check white balls range
    for num in white_balls:
        if not (WHITE_BALL_MIN <= num <= WHITE_BALL_MAX):
            return False, f"White ball {num} is outside range {WHITE_BALL_MIN}-{WHITE_BALL_MAX}"

    # Check for duplicates in white balls
    if len(white_balls) != len(set(white_balls)):
        return False, "Duplicate numbers found in white balls"

    # Check powerball range
    if not (POWERBALL_MIN <= powerball <= POWERBALL_MAX):
        return False, f"Powerball {powerball} is outside range {POWERBALL_MIN}-{POWERBALL_MAX}"

    return True, ""


if __name__ == "__main__":
    # Display configuration when run directly
    print(f"{APP_NAME} Configuration")
    print("=" * 50)
    for key, value in get_config_summary().items():
        print(f"{key}: {value}")
