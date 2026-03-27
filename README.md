# AI Medical Diagnosis Expert System

A machine learning-based medical diagnosis system that uses Naive Bayes classifier to predict diseases based on patient symptoms.

## Features

- **Symptom-based Disease Prediction**: Input symptoms and get probable disease diagnoses
- **Confidence Scoring**: Predictions come with confidence percentages
- **Data Cleaning**: Automatic handling of missing values
- **Interactive CLI**: User-friendly command-line interface

## Requirements

- Python 3.7 or higher
- pandas, numpy, scikit-learn

## Setup Instructions

### Windows Setup

**Step 1: Open Command Prompt or PowerShell**

**Step 2: Create Virtual Environment**
```bash
python -m venv venv
venv\Scripts\activate
```

**Step 3: Install Dependencies**
```bash
pip install -r requirements.txt
```

**Step 4: Download Dataset**
- Download `Training.csv` from Kaggle
- Place it in the project folder

**Step 5: Run the Application**
```bash
python main.py
```

---

### macOS / Linux Setup

**Step 1: Open Terminal**

**Step 2: Create Virtual Environment**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Step 3: Install Dependencies**
```bash
pip install -r requirements.txt
```

**Step 4: Download Dataset**
- Download `Training.csv` from Kaggle
- Place it in the project folder

**Step 5: Run the Application**
```bash
python3 main.py
```

---

## Usage

Once running, enter symptoms separated by commas:

```
Enter symptoms: fever, cough, headache
Output: Predicted Disease: Influenza (Confidence: 87.5%)
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| 'Training.csv' not found | Download from Kaggle and place in project folder |
| ImportError | Run `pip install -r requirements.txt` again |
| Python not found | Install from [python.org](https://www.python.org) |
| Permission denied on macOS | Use `python3` instead of `python` |

## Project Files

- `main.py` - Main application
- `Training.csv` - Dataset (download separately)
- `requirements.txt` - Python dependencies
- `code.txt` - Code documentation
- `project.txt` - Project description

## License

MIT License - Educational purposes only

## Disclaimer

This system is for educational purposes only. Always consult a qualified healthcare professional for medical advice.
