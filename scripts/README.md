# Utility Scripts Directory

This directory contains utility scripts, test files, and maintenance tools that are not part of the core application but provide useful functionality for development, testing, and system maintenance.

## Scripts Overview

### Development & Testing

**`test_automl_system.py`**
- **Purpose:** Test suite for AutoML functionality
- **Usage:** `python scripts/test_automl_system.py`
- **Description:** Validates AutoML tuning and experiment tracking

**`persistent_model_test_suite.py`**
- **Purpose:** Test suite for model persistence
- **Usage:** `python scripts/persistent_model_test_suite.py`
- **Description:** Tests model storage and retrieval functionality

### Maintenance & Cleanup

**`system_cleanup_analyzer.py`**
- **Purpose:** Analyze system for cleanup opportunities
- **Usage:** `python scripts/system_cleanup_analyzer.py`
- **Description:** Identifies redundant files, old data, and cleanup candidates

**`prediction_data_cleaner.py`**
- **Purpose:** Clean prediction data
- **Usage:** `python scripts/prediction_data_cleaner.py`
- **Description:** Removes invalid or duplicate prediction data

**`fix_experiment_tracker.py`**
- **Purpose:** Repair experiment tracking database
- **Usage:** `python scripts/fix_experiment_tracker.py`
- **Description:** Fixes corrupted experiment tracker data

### Migration & Data Management

**`migrate_legacy_predictions.py`**
- **Purpose:** Migrate old prediction format to new system
- **Usage:** `python scripts/migrate_legacy_predictions.py`
- **Description:** Converts joblib predictions to SQLite database

### Alternative UIs & Demos

**`automl_demo.py`**
- **Purpose:** Standalone AutoML demonstration
- **Usage:** `streamlit run scripts/automl_demo.py`
- **Description:** Alternative interface for AutoML features

**`hyperparameter_tuning_ui.py`**
- **Purpose:** Dedicated hyperparameter tuning interface
- **Usage:** `streamlit run scripts/hyperparameter_tuning_ui.py`
- **Description:** Advanced tuning controls and visualization

**`ml_tuning.py`**
- **Purpose:** Machine learning model tuning utilities
- **Usage:** `python scripts/ml_tuning.py`
- **Description:** Standalone ML tuning tools

### Visualization & Analysis

**`ml_system_relationship_diagram.py`**
- **Purpose:** Generate ML system architecture diagrams
- **Usage:** `python scripts/ml_system_relationship_diagram.py`
- **Description:** Visualizes relationships between ML components

### Packaging & Distribution

**`create_download_package.py`**
- **Purpose:** Create distribution package
- **Usage:** `python scripts/create_download_package.py`
- **Description:** Packages application for distribution

**`check_zip.py`**
- **Purpose:** Validate distribution packages
- **Usage:** `python scripts/check_zip.py [filename]`
- **Description:** Checks integrity of zip packages

## Usage Notes

### Running Scripts

Most scripts can be run directly from the repository root:

```bash
# From repository root
python scripts/script_name.py

# Or for Streamlit-based scripts
streamlit run scripts/script_name.py
```

### Dependencies

These scripts may have additional dependencies beyond the core application requirements. Check individual script headers for specific requirements.

### Safety

- **Backup data** before running cleanup or migration scripts
- Test scripts in a development environment first
- Review script output before confirming destructive operations

## Integration with Main Application

These scripts are **not** loaded by the main application (`app.py`). They are standalone tools for:
- Development and testing
- System maintenance
- Data migration
- Alternative workflows

## Development

When adding new utility scripts:

1. Place them in this `scripts/` directory
2. Add entry to this README
3. Include usage instructions in script docstring
4. Note any additional dependencies

## See Also

- [Main Application](../app.py) - Primary Streamlit application
- [Core Modules](../core/) - Core application package
- [Setup Guide](../SETUP_GUIDE.md) - Installation instructions
- [Refactoring Summary](../REFACTORING_SUMMARY.md) - Architecture changes

---

*Last Updated: 2025-11-18*
