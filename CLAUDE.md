# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Powerball Insights** is a Streamlit-based application for analyzing Powerball lottery data using statistical analysis and machine learning predictions. The system combines interactive visualizations, ML-powered predictions, and AI-powered natural language queries.

## Development Commands

### Running the Application
```bash
# Start the Streamlit web application
streamlit run app.py

# Access at http://localhost:8501
```

### Dependency Management
```bash
# Install dependencies (uses uv for package management)
uv pip install -r requirements.txt

# Or if using pip directly
pip install -r requirements.txt
```

### Running Standalone Scripts
Several utility scripts can be run independently:
```bash
# Test ML model predictions system
python persistent_model_test_suite.py

# Test prediction storage system
python prediction_storage_test_suite.py

# Data maintenance and cleaning
python data_maintenance.py

# Migrate legacy predictions to modern SQLite system
python migrate_legacy_predictions.py

# Date format standardization
python date_format_standardization.py

# System visualization and analysis
python system_relationship_visualizer.py
```

## Architecture Overview

### Core Storage Pattern

The application uses a **singleton storage pattern** accessed via:
```python
from core import store
df = store.latest()        # Read latest versioned data
store.ingest(df)          # Write new versioned data
store.set_latest(df)      # Update current version in-place
```

**Storage locations:**
- `data/history_YYYYMMDD_HHMMSS.parquet` - Versioned data snapshots
- `data/_meta.joblib` - Version metadata tracking
- `data/model_predictions.db` - SQLite database for ML predictions
- `data/powerball_complete_dataset.csv` - Primary CSV dataset

### Dual Storage Architecture

**CRITICAL**: The system operates with two parallel storage systems:

1. **Legacy System (Joblib-based)**:
   - Files: `data/prediction_history.joblib`, `data/prediction_models.joblib`
   - Used by: `prediction_system.py`
   - Status: Still active but being phased out

2. **Modern System (SQLite-based)**:
   - Database: `data/model_predictions.db`
   - Tables: `model_predictions`, `prediction_sets`
   - Used by: `persistent_model_predictions.py`, `ml_experimental.py`
   - Status: Primary storage for new predictions

**Important**: When working with predictions, use the SQLite-based system (`PersistentModelPredictionManager`) for new code.

### Date Format Standardization Issue

**CRITICAL KNOWN ISSUE**: Mixed date formats exist across the system:
- **CSV files**: Use `MM/DD/YYYY` format (non-compliant)
- **SQLite database**: Uses ISO 8601 `YYYY-MM-DD HH:MM:SS` (compliant)
- **Manual entry**: Produces `YYYY-MM-DD` format (compliant)

**When working with dates:**
1. Use `pandas.to_datetime()` for flexible parsing
2. Use `core/utils.py` `to_datetime()` function for standardized conversion
3. Always output dates in `YYYY-MM-DD` format
4. The `datetime_manager` module provides centralized date/time handling

See `UPDATED_BACKEND_ARCHITECTURE_REPORT.md` for detailed analysis.

### Module Structure

```
app.py                          # Main Streamlit entry point
__init__.py                     # Package initialization with store singleton
storage.py                      # Core versioned data storage

Core Analysis Modules (imported via app.py):
├── ingest.py                   # Data upload and manual entry
├── csv_formatter.py            # CSV format detection and parsing
├── data_maintenance.py         # Data cleaning and validation
├── frequency.py                # Number frequency analysis
├── dow_analysis.py             # Day-of-week patterns
├── time_trends.py              # Temporal trend analysis
├── inter_draw.py               # Draw interval analysis
├── combos.py                   # Combinatorial number analysis
├── sums.py                     # Sum distribution analysis
└── llm_query.py                # AI-powered natural language queries

ML Systems:
├── ml_experimental.py          # Primary ML training interface
├── persistent_model_predictions.py   # SQLite prediction storage manager
├── ml_prediction_interface.py        # Prediction display layer
├── modernized_prediction_system.py   # Enhanced prediction generation
├── prediction_system.py              # Legacy prediction system (joblib)
├── automl_simple.py                  # Simplified AutoML interface
└── automl_demo.py                    # Hyperparameter tuning demos

Utilities:
├── utils.py                    # Date conversion utilities
├── datetime_manager.py         # Centralized datetime handling
├── json_serialization_utils.py # JSON handling for predictions
└── experiment_tracker.py       # ML experiment tracking
```

### ML Model Architecture

**Supported Models:**
- Ridge Regression (baseline linear model)
- Random Forest (ensemble method)
- Gradient Boosting (advanced ensemble)

**Feature Engineering:**
- Frequency features (how often numbers appear)
- Recency features (days since last appearance)
- Temporal features (ordinal time, trends)
- Combinatorial features (number patterns)

**Prediction Storage:**
- Each model stores 5 predictions per run
- Predictions grouped by `prediction_set_id`
- Versioned with timestamps and performance metrics
- Stored in SQLite with JSON-serialized metadata

### Streamlit Page Navigation

The app uses dynamic module import:
```python
PAGES = {
    "Upload / Data": "ingest",
    "CSV Formatter": "csv_formatter",
    "ML Experimental": "ml_experimental",
    # ... etc
}
# Each module must have a render_page() function
```

When adding new pages:
1. Create module in root directory (will be moved to `core/` structure)
2. Implement `render_page()` function
3. Add to `PAGES` dictionary in `app.py`

## Key Technical Considerations

### Working with Predictions

Use `PersistentModelPredictionManager` for all new prediction code:
```python
from persistent_model_predictions import PersistentModelPredictionManager

manager = PersistentModelPredictionManager()
manager.save_prediction_set(model_name, predictions, metadata)
predictions = manager.get_latest_predictions(model_name)
```

**Schema:**
- `white_numbers`: JSON array of 5 integers (1-69)
- `powerball`: Single integer (1-26)
- `probability`: Float confidence score
- `features_used`: JSON array of feature names
- `hyperparameters`: JSON object of model parameters
- `performance_metrics`: JSON object with MAE, RMSE, etc.

### Data Validation Rules

**Number constraints:**
- White balls: 1-69 (5 unique numbers per draw)
- Powerball: 1-26 (single number)

**Date handling:**
- Always parse with `pandas.to_datetime()` or `utils.to_datetime()`
- Store in `YYYY-MM-DD` format
- Use `datetime_manager` for timezone-aware operations

### AI Integration (Optional)

The system supports AI-powered queries via:
- **OpenAI GPT-4o**: Set `OPENAI_API_KEY` environment variable
- **Anthropic Claude-3.5-Sonnet**: Set `ANTHROPIC_API_KEY` environment variable

Module: `llm_query.py` handles natural language analysis requests.

## Known Issues & Migration Tasks

1. **Date Format Standardization**: Primary CSV uses `MM/DD/YYYY` instead of `YYYY-MM-DD`
   - Migration plan documented in `UPDATED_BACKEND_ARCHITECTURE_REPORT.md`
   - Use `date_format_standardization.py` for conversion

2. **Dual Storage System**: Legacy joblib and modern SQLite running in parallel
   - Use `migrate_legacy_predictions.py` to migrate old predictions
   - Prefer SQLite-based system for new code

3. **Module Organization**: Core modules not yet in `core/` subdirectory
   - System expects imports like `from core.module import ...` but files are in root
   - App uses dynamic import: `importlib.import_module(f"core.{page_module}")`

## Configuration

### Environment Variables
```bash
# Optional: AI-powered features
export OPENAI_API_KEY="your-key-here"
export ANTHROPIC_API_KEY="your-key-here"
```

### Streamlit Config
Configuration in `.streamlit/config.toml`:
```toml
[server]
headless = true
address = "0.0.0.0"
port = 5000
```

## Documentation

Key architecture reports:
- `UPDATED_BACKEND_ARCHITECTURE_REPORT.md` - System architecture and date format analysis
- `ML_MODEL_STORAGE_PREDICTION_ANALYSIS_REPORT.md` - ML system architecture
- `DATE_TIME_ARCHITECTURE_ANALYSIS_REPORT.md` - DateTime handling analysis
- `BACKEND_ARCHITECTURE_REPORT.md` - Original backend architecture

## Version

Current stable version: **v0.1.1** (defined in `__init__.py`)
