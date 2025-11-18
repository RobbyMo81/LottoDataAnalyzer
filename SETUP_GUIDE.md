# Powerball Insights - Setup Guide
**Complete Installation and Configuration Instructions**

---

## Table of Contents
1. [Quick Start](#quick-start)
2. [Detailed Installation](#detailed-installation)
3. [Configuration](#configuration)
4. [Running the Application](#running-the-application)
5. [Data Management](#data-management)
6. [Troubleshooting](#troubleshooting)
7. [Development Setup](#development-setup)

---

## Quick Start

For users who want to get started immediately:

```bash
# 1. Clone the repository
git clone https://github.com/RobbyMo81/LottoDataAnalyzer.git
cd LottoDataAnalyzer

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the application
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

---

## Detailed Installation

### Prerequisites

**Required:**
- Python 3.11 or higher
- pip (Python package manager)
- 200+ MB free disk space

**Optional (for AI features):**
- OpenAI API key for GPT-4o integration
- Anthropic API key for Claude integration

### Step 1: Install Python

**Check if Python is installed:**
```bash
python --version
```

If Python is not installed or version is below 3.11:
- **Windows:** Download from [python.org](https://www.python.org/downloads/)
- **macOS:** Use Homebrew: `brew install python@3.11`
- **Linux:** Use your package manager: `sudo apt install python3.11`

### Step 2: Clone the Repository

```bash
git clone https://github.com/RobbyMo81/LottoDataAnalyzer.git
cd LottoDataAnalyzer
```

### Step 3: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

**Installation Time:** Approximately 2-5 minutes depending on your internet connection.

**Verify installation:**
```bash
pip list | grep streamlit
pip list | grep pandas
pip list | grep scikit-learn
```

---

## Configuration

### Basic Configuration

The application works out-of-the-box with default settings. All configuration is centralized in `core/config.py`.

### Optional: AI Features Configuration

To enable AI-powered analysis features:

**1. Create environment variables file:**

```bash
# Create .env file (not committed to git)
touch .env
```

**2. Add your API keys to `.env`:**

```bash
# OpenAI Configuration (for natural language queries)
OPENAI_API_KEY=sk-your-openai-api-key-here

# Anthropic Configuration (for advanced analysis)
ANTHROPIC_API_KEY=sk-ant-your-anthropic-api-key-here
```

**3. Load environment variables:**

```bash
# On macOS/Linux, add to ~/.bashrc or ~/.zshrc:
export $(cat .env | xargs)

# On Windows, set environment variables in System Properties
# Or load them in PowerShell:
Get-Content .env | ForEach-Object {
    $name, $value = $_.split('=')
    Set-Content env:\$name $value
}
```

### Directory Structure

After installation, your directory structure should look like:

```
LottoDataAnalyzer/
├── app.py                    # Main application entry point
├── requirements.txt          # Python dependencies
├── SETUP_GUIDE.md           # This file
├── README.md                # Project documentation
├── core/                    # Core application package
│   ├── __init__.py         # Package initialization
│   ├── config.py           # Centralized configuration
│   ├── storage.py          # Data storage management
│   ├── utils.py            # Utility functions
│   ├── ingest.py           # Data upload module
│   ├── frequency.py        # Frequency analysis
│   ├── ml_experimental.py  # Machine learning features
│   └── ... (other modules)
├── data/                    # Data directory (auto-created)
│   ├── backups/            # Automatic backups
│   ├── exports/            # Data exports
│   └── models/             # ML model storage
└── .gitignore              # Git ignore rules
```

---

## Running the Application

### Standard Launch

```bash
streamlit run app.py
```

The application will:
1. Start the Streamlit server
2. Open your default browser to `http://localhost:8501`
3. Display the Powerball Insights interface

### Custom Port

```bash
streamlit run app.py --server.port 8080
```

### Headless Mode (for servers)

```bash
streamlit run app.py --server.headless true
```

### Network Access

To allow access from other devices on your network:

```bash
streamlit run app.py --server.address 0.0.0.0
```

---

## Data Management

### Loading Initial Data

**Option 1: Upload via Web Interface**
1. Launch the application
2. Navigate to "Upload / Data" in the sidebar
3. Click "Browse files" and select your Powerball CSV file
4. Click "Save as default dataset"

**Option 2: Manual File Placement**
1. Place your CSV file in the `data/` directory
2. Name it `powerball_history.csv`
3. Ensure it has columns: `draw_date, n1, n2, n3, n4, n5, powerball`

### Date Format Requirements

**All dates must be in YYYY-MM-DD format:**
```csv
draw_date,n1,n2,n3,n4,n5,powerball
2025-05-31,1,29,37,56,68,13
2025-05-28,23,27,32,35,59,11
```

**The application will automatically convert from:**
- MM/DD/YYYY (US format)
- DD/MM/YYYY (European format)
- Other common date formats

### Sample Data CSV Format

```csv
draw_date,n1,n2,n3,n4,n5,powerball
2025-05-31,1,29,37,56,68,13
2025-05-28,23,27,32,35,59,11
2025-05-26,13,47,52,64,67,25
2025-05-24,1,2,17,27,63,14
```

**Column Requirements:**
- `draw_date`: Date of drawing (YYYY-MM-DD)
- `n1` through `n5`: White ball numbers (1-69, no duplicates)
- `powerball`: Powerball number (1-26)

---

## Troubleshooting

### Common Issues

**1. Module Not Found Error**

```
ModuleNotFoundError: No module named 'streamlit'
```

**Solution:**
```bash
pip install -r requirements.txt
```

**2. Port Already in Use**

```
Error: Port 8501 is already in use
```

**Solution:**
```bash
streamlit run app.py --server.port 8502
```

**3. Data File Not Found**

```
No data available. Please upload data.
```

**Solution:**
- Navigate to "Upload / Data" page
- Upload a valid Powerball CSV file
- Or place `powerball_history.csv` in the `data/` directory

**4. Date Parsing Errors**

```
ValueError: time data does not match format
```

**Solution:**
- Ensure dates are in YYYY-MM-DD format
- Or use the CSV Formatter page to standardize dates

**5. Permission Denied (data directory)**

```
PermissionError: [Errno 13] Permission denied: 'data/'
```

**Solution:**
```bash
chmod -R 755 data/
```

### Performance Issues

**Slow Loading:**
- Check CSV file size (recommended < 50 MB)
- Ensure adequate RAM (minimum 2 GB free)
- Close unused browser tabs

**High Memory Usage:**
- Limit historical data to 5,000 most recent draws
- Clear browser cache
- Restart Streamlit server

---

## Development Setup

### For Contributors

**1. Install development dependencies:**

```bash
pip install -r requirements.txt
pip install pytest black flake8 mypy
```

**2. Run code formatters:**

```bash
# Format code
black core/ app.py

# Check code style
flake8 core/ app.py

# Type checking
mypy core/ app.py
```

**3. Run tests:**

```bash
pytest tests/
```

### Code Structure Guidelines

- All core modules in `core/` package
- Use centralized config from `core/config.py`
- Date handling via `core/utils.py` functions
- Follow PEP 8 style guidelines
- Add docstrings to all functions

### Making Changes

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes
3. Test thoroughly
4. Commit with descriptive messages
5. Push and create pull request

---

## Advanced Configuration

### Streamlit Configuration

Create `.streamlit/config.toml` for custom settings:

```toml
[server]
port = 8501
headless = false
address = "localhost"

[browser]
gatherUsageStats = false
serverAddress = "localhost"
serverPort = 8501

[theme]
primaryColor = "#FF6B6B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"
```

### Database Configuration

The application uses SQLite databases stored in `data/`:
- `model_predictions.db`: ML predictions and model metadata
- `experiment_tracker.db`: AutoML experiment tracking

**To reset databases:**
```bash
rm data/*.db
```

The databases will be recreated on next application launch.

---

## Getting Help

### Documentation
- **Main README:** [README.md](README.md)
- **Architecture Reports:** See `*_REPORT.md` files
- **Inline Help:** Click "About & Documentation" in the sidebar

### Support
- **GitHub Issues:** [Report bugs or request features](https://github.com/RobbyMo81/LottoDataAnalyzer/issues)
- **Discussions:** [Ask questions or share ideas](https://github.com/RobbyMo81/LottoDataAnalyzer/discussions)

### Resources
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)

---

## Next Steps

After setup:
1. **Load Data:** Upload Powerball historical data
2. **Explore Analysis:** Try frequency analysis, trends, combinations
3. **Train Models:** Use ML Experimental or AutoML features
4. **Generate Predictions:** Create predictions based on historical patterns
5. **Ask Questions:** Use AI query feature (if configured)

---

**Happy Analyzing! 🎯**

*Remember: Lottery games are games of chance. This application is for educational and entertainment purposes only.*
