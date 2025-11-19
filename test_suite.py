#!/usr/bin/env python3
"""
Comprehensive Test Suite for LottoDataAnalyzer
Tests module structure, imports, configuration, and basic functionality
"""

import sys
import traceback
from pathlib import Path

# Test results tracking
test_results = {
    "passed": [],
    "failed": [],
    "warnings": []
}

def test_result(name, success, message=""):
    """Record test result"""
    if success:
        test_results["passed"].append(f"✅ {name}")
        print(f"✅ PASS: {name}")
    else:
        test_results["failed"].append(f"❌ {name}: {message}")
        print(f"❌ FAIL: {name}")
        if message:
            print(f"   Error: {message}")
    return success

def test_warning(name, message):
    """Record warning"""
    test_results["warnings"].append(f"⚠️  {name}: {message}")
    print(f"⚠️  WARN: {name}: {message}")

print("=" * 70)
print("LOTTODATA ANALYZER - COMPREHENSIVE TEST SUITE")
print("=" * 70)
print()

# ============================================================================
# TEST 1: Core Package Structure
# ============================================================================
print("TEST SUITE 1: Package Structure")
print("-" * 70)

try:
    import core
    test_result("Core package import", True)
except Exception as e:
    test_result("Core package import", False, str(e))
    sys.exit(1)

try:
    version = core.__version__
    test_result(f"Core package version ({version})", True)
except Exception as e:
    test_result("Core package version", False, str(e))

try:
    store = core.store
    test_result("Core store singleton accessible", store is not None)
except Exception as e:
    test_result("Core store singleton", False, str(e))

print()

# ============================================================================
# TEST 2: Configuration System
# ============================================================================
print("TEST SUITE 2: Configuration System")
print("-" * 70)

try:
    from core import config
    test_result("Configuration module import", True)
except Exception as e:
    test_result("Configuration module import", False, str(e))
    sys.exit(1)

# Test key configuration constants
config_tests = [
    ("STANDARD_DATE_FORMAT", "%Y-%m-%d"),
    ("WHITE_BALL_MAX", 69),
    ("POWERBALL_MAX", 26),
    ("WHITE_BALL_MIN", 1),
    ("POWERBALL_MIN", 1),
]

for const_name, expected_value in config_tests:
    try:
        actual = getattr(config, const_name)
        success = actual == expected_value
        test_result(f"Config.{const_name} = {actual}", success,
                   f"Expected {expected_value}, got {actual}" if not success else "")
    except Exception as e:
        test_result(f"Config.{const_name}", False, str(e))

# Test configuration paths
try:
    data_dir = config.DATA_DIR
    test_result(f"DATA_DIR exists ({data_dir})", data_dir.exists())
except Exception as e:
    test_result("DATA_DIR", False, str(e))

# Test config helper function
try:
    summary = config.get_config_summary()
    test_result("get_config_summary()", isinstance(summary, dict))
except Exception as e:
    test_result("get_config_summary()", False, str(e))

# Test validation function
try:
    valid, msg = config.validate_number_ranges([1, 2, 3, 4, 5], 13)
    test_result("validate_number_ranges() - valid input", valid)

    valid, msg = config.validate_number_ranges([1, 2, 3, 4, 70], 13)
    test_result("validate_number_ranges() - invalid white ball", not valid)

    valid, msg = config.validate_number_ranges([1, 2, 3, 4, 5], 30)
    test_result("validate_number_ranges() - invalid powerball", not valid)
except Exception as e:
    test_result("validate_number_ranges()", False, str(e))

print()

# ============================================================================
# TEST 3: Date Utilities
# ============================================================================
print("TEST SUITE 3: Date Utilities")
print("-" * 70)

try:
    from core.utils import (
        parse_date_flexible,
        format_date_standard,
        standardize_date_column,
        validate_date_format
    )
    test_result("Date utility imports", True)
except Exception as e:
    test_result("Date utility imports", False, str(e))
    sys.exit(1)

# Test date parsing
date_tests = [
    ("2025-05-31", "2025-05-31"),
    ("05/31/2025", "2025-05-31"),
    ("31/05/2025", "2025-05-31"),
]

for input_date, expected in date_tests:
    try:
        parsed = parse_date_flexible(input_date)
        formatted = format_date_standard(parsed)
        success = formatted == expected
        test_result(f"Parse '{input_date}' → '{formatted}'", success,
                   f"Expected {expected}, got {formatted}" if not success else "")
    except Exception as e:
        test_result(f"Parse '{input_date}'", False, str(e))

# Test date validation
try:
    test_result("validate_date_format('2025-05-31')",
               validate_date_format("2025-05-31"))
    test_result("validate_date_format('05/31/2025') should fail",
               not validate_date_format("05/31/2025"))
except Exception as e:
    test_result("validate_date_format()", False, str(e))

# Test DataFrame date standardization
try:
    import pandas as pd
    df = pd.DataFrame({
        'draw_date': ['05/31/2025', '05/28/2025', '05/26/2025'],
        'n1': [1, 23, 13]
    })
    df_std = standardize_date_column(df, 'draw_date')
    success = df_std['draw_date'].iloc[0] == '2025-05-31'
    test_result("standardize_date_column() on DataFrame", success)
except Exception as e:
    test_result("standardize_date_column()", False, str(e))

print()

# ============================================================================
# TEST 4: Core Module Imports
# ============================================================================
print("TEST SUITE 4: Core Module Imports")
print("-" * 70)

core_modules = [
    "storage",
    "utils",
    "frequency",
    "combos",
    "dow_analysis",
    "time_trends",
    "inter_draw",
    "sums",
    "ingest",
    "csv_formatter",
    "data_maintenance",
    "ml_experimental",
    "automl_simple",
    "prediction_system",
    "persistent_model_predictions",
    "system_relationship_visualizer",
]

for module_name in core_modules:
    try:
        exec(f"from core import {module_name}")
        test_result(f"Import core.{module_name}", True)
    except Exception as e:
        test_result(f"Import core.{module_name}", False, str(e))

print()

# ============================================================================
# TEST 5: Storage System
# ============================================================================
print("TEST SUITE 5: Storage System")
print("-" * 70)

try:
    from core.storage import get_store
    store = get_store()
    test_result("get_store() returns instance", store is not None)

    # Test empty dataframe retrieval
    df = store.latest()
    test_result("store.latest() returns DataFrame", True)

    # Test if empty (no data ingested yet)
    if df.empty:
        test_warning("Storage", "No data ingested yet (expected for fresh install)")
    else:
        test_result(f"Data loaded ({len(df)} rows)", True)

except Exception as e:
    test_result("Storage system", False, str(e))

print()

# ============================================================================
# TEST 6: Application Entry Point
# ============================================================================
print("TEST SUITE 6: Application Entry Point")
print("-" * 70)

try:
    import importlib.util
    spec = importlib.util.spec_from_file_location("app", "app.py")
    test_result("app.py can be loaded", spec is not None)
except Exception as e:
    test_result("app.py loading", False, str(e))

# Check if streamlit is importable
try:
    import streamlit as st
    test_result("Streamlit import", True)
except Exception as e:
    test_result("Streamlit import", False, str(e))

print()

# ============================================================================
# TEST 7: Directory Structure
# ============================================================================
print("TEST SUITE 7: Directory Structure")
print("-" * 70)

required_dirs = [
    "core",
    "data",
    "data/backups",
    "data/exports",
    "data/models",
    "scripts",
]

for dir_path in required_dirs:
    path = Path(dir_path)
    test_result(f"Directory exists: {dir_path}", path.exists() and path.is_dir())

required_files = [
    "app.py",
    "requirements.txt",
    "SETUP_GUIDE.md",
    "REFACTORING_SUMMARY.md",
    "core/__init__.py",
    "core/config.py",
    "core/utils.py",
    "core/storage.py",
]

for file_path in required_files:
    path = Path(file_path)
    test_result(f"File exists: {file_path}", path.exists() and path.is_file())

print()

# ============================================================================
# TEST 8: Python Version Compatibility
# ============================================================================
print("TEST SUITE 8: System Compatibility")
print("-" * 70)

python_version = sys.version_info
test_result(f"Python version {python_version.major}.{python_version.minor}.{python_version.micro}",
           python_version >= (3, 11))

if python_version < (3, 11):
    test_warning("Python version", "Python 3.11+ recommended for optimal compatibility")

print()

# ============================================================================
# FINAL RESULTS
# ============================================================================
print("=" * 70)
print("TEST RESULTS SUMMARY")
print("=" * 70)

total_passed = len(test_results["passed"])
total_failed = len(test_results["failed"])
total_warnings = len(test_results["warnings"])
total_tests = total_passed + total_failed

print(f"\nTotal Tests Run: {total_tests}")
print(f"✅ Passed: {total_passed}")
print(f"❌ Failed: {total_failed}")
print(f"⚠️  Warnings: {total_warnings}")

if total_failed == 0:
    print("\n🎉 ALL TESTS PASSED! Application is ready to use.")
    success_rate = 100.0
else:
    success_rate = (total_passed / total_tests * 100) if total_tests > 0 else 0
    print(f"\n⚠️  Success Rate: {success_rate:.1f}%")
    print("\nFailed Tests:")
    for failure in test_results["failed"]:
        print(f"  {failure}")

if total_warnings > 0:
    print("\nWarnings:")
    for warning in test_results["warnings"]:
        print(f"  {warning}")

print("\n" + "=" * 70)

# Exit with appropriate code
sys.exit(0 if total_failed == 0 else 1)
