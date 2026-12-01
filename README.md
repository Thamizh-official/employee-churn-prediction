# RetainAI — Employee Churn Prediction System

[![Node.js](https://img.shields.io/badge/Runtime-Node.js-339933?logo=nodedotjs&logoColor=white)](https://nodejs.org/)
[![Express](https://img.shields.io/badge/Backend-Express_4-000000?logo=express&logoColor=white)](https://expressjs.com/)
[![ML Engine](https://img.shields.io/badge/ML-Pure_JavaScript-F7DF1E?logo=javascript&logoColor=black)](#scoring-engine)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](package.json)

**RetainAI** is a Python-free HR attrition analytics and employee churn prediction platform built entirely in JavaScript. It combines a Logistic Regression scoring model with rule-based interaction adjustments, an Express REST API, a persistent JSON data store (with an optional MySQL schema), and an interactive Chart.js dashboard.

---

## Core Capabilities

- **HR Analytics Dashboard**: Displays live KPIs (total monitored employees, overall churn risk rate, high-risk headcount, average job satisfaction) alongside department attrition, risk-tier distribution, and overtime impact charts.
- **Single-Employee Churn Predictor**: Evaluates 12 workforce attributes (age, salary with INR/USD handling, department, job role, total working years, tenure, overtime, job satisfaction, performance rating, work-life balance, years since last promotion, and commute distance) to return:
  - Calibrated churn probability (`3%`–`97%`) and risk tier (`Low`, `Moderate`, `High`)
  - Explainable positive and negative contributing factors with impact weights
  - Automated HR retention recommendations (workload caps, compensation reviews, promotion pathing, remote flexibility)
- **Batch CSV Processing**: Accepts `.csv` uploads (including a ready-to-test [`public/sample_employees.csv`](public/sample_employees.csv)), runs bulk scoring via `/api/batch-predict`, and exports results back to CSV.
- **Employee Directory (CRUD)**: Searchable and filterable employee records persisted to `data/employees.json`, supporting updates (with automatic risk recalculation) and deletions.
- **Zero-Server Browser Mode**: Opening `public/index.html` directly runs the same prediction math client-side without requiring Node.js.

---

## Scoring Engine

Implemented in [`ml-model.js`](ml-model.js) without external ML runtimes:

1. **Z-Score Standardization**: Numerical inputs are normalized against baseline mean and standard deviation constants (`SCALER_PARAMS`).
2. **Weighted Linear Combination & Sigmoid**: Applies trained coefficients (`WEIGHTS`) across numerical features, overtime flags, departments, and job roles, then maps `z` through `1 / (1 + e^-z)`.
3. **Interaction Rules**: Applies targeted adjustments for severe burnout (overtime + low work-life balance + low satisfaction), promotion stagnation (5+ years without promotion despite strong performance), low pay at high tenure, and strong retention buffers.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend** | Node.js, Express (`^4.19.2`), `cors`, `multer` |
| **ML Inference** | Pure JavaScript (`ml-model.js`) |
| **Frontend** | HTML5, CSS3, Vanilla JS (ES6+), Chart.js, Font Awesome |
| **Persistence** | Automatic JSON store (`data/employees.json`) + optional MySQL (`schema.sql`) |

---

## Project Layout

```text
employee-churn-prediction/
├── server.js                  # Express HTTP server & REST API (default port 3050)
├── ml-model.js                # Pure-JS Z-score scaler, logistic regression & rule engine
├── database.js                # JSON file store with auto-seeded initial records & analytics
├── schema.sql                 # Optional MySQL schema (employee_churn_db.employees)
├── package.json               # Dependencies and npm scripts
├── run.bat / run_app.bat      # Windows quick-launch scripts (Port 3050)
├── RUN_ON_ANY_PC.bat          # Portable launcher checking local/PortableTools node.exe
├── data/
│   └── employees.json         # Persistent employee assessment store
└── public/
    ├── index.html             # Single-page dashboard UI
    ├── app.js                 # Frontend controller, charts, CSV parser & client-side scoring
    ├── styles.css             # UI styling
    └── sample_employees.csv   # Sample batch dataset
```

---

## Setup & Running

### 1. Standard Node.js Workflow

```bash
npm install
npm start
```

For development with automatic file watching:

```bash
npm run dev
```

Open **`http://localhost:3050`** in your browser.

### 2. Windows One-Click Launch

Double-click `run.bat` or `RUN_ON_ANY_PC.bat` to start `server.js` on port `3050` and open `http://127.0.0.1:3050` automatically.

### 3. Optional MySQL Schema

To initialize the relational table in MySQL:

```sql
SOURCE schema.sql;
```

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PORT` | `3050` | HTTP port bound by `server.js` |

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/predict` | Compute churn probability, risk level, factors, and recommendations for one employee |
| `POST` | `/api/batch-predict` | Score an array of employee objects under `{ employees: [...] }` |
| `GET` | `/api/employees` | Retrieve all stored employee assessments |
| `POST` | `/api/employees` | Score and save a new employee record |
| `PUT` | `/api/employees/:id` | Update an employee record and recalculate churn metrics |
| `DELETE` | `/api/employees/:id` | Delete an employee record by `id` |
| `GET` | `/api/analytics` | Return aggregated dashboard metrics |
