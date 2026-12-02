# amazon-analyst-board
Amazon sales analyst dashboard with forecast and anomaly detection (demo data)

Amazon Sales Analyst Dashboard (Python, Streamlit, Pandas, Plotly, Statsmodels, Gemini API)
Live: faisal-amazon-board.streamlit.app | GitHub: github.com/tumhara-username/amazon-analyst-board
- Built an interactive sales dashboard with KPIs, filters, CSV upload and period-over-period comparison on simulated Amazon-style data
- Developed a 30-day Holt-Winters sales forecast with backtesting; achieved X% MAPE against Y% for a repeat-last-week baseline
- Implemented robust anomaly detection (same-weekday baseline, MAD z-score) with driver analysis to explain unusual days
- Added a natural-language analyst: LLM converts questions into a JSON query plan that pandas executes safely, with no model-generated code
- Automated daily data updates with GitHub Actions and deployed on Streamlit Community Cloud

- <img width="1342" height="636" alt="image" src="https://github.com/user-attachments/assets/2e6e1538-69f8-4406-acc8-f766385a20de" />
<img width="997" height="570" alt="image" src="https://github.com/user-attachments/assets/5fd39fe4-417c-42ad-b5e1-3f9185a136a8" />
<img width="932" height="558" alt="image" src="https://github.com/user-attachments/assets/5d5d8e98-2319-498d-8282-203941ccb2e1" />
