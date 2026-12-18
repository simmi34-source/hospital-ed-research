# Hospital ED Admissions & Staffing Surge

A beginner-friendly Python time-series dashboard using synthetic daily emergency department admissions data.

## Features
- Admissions overview KPIs
- Daily trend and 7-day moving average
- Weekday pattern
- Illustrative staffing estimate
- Surge-day threshold analysis
- 14-day weekday-average baseline forecast
- Dataset preview

## Setup (Mac)
```bash
cd Hospital_ED_Time_Series_Project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python generate_data.py
streamlit run app.py
```

Open the local URL shown in Terminal (usually http://localhost:8501).

## Important
All records are synthetic and for education only. The staffing ratio is an illustrative assumption, not clinical guidance.
