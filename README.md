# EvalAI - AI Exam Grader & Database

An Automated Short Answer Grading (ASAG) and Database platform that evaluates student answers using Machine Learning, TF-IDF semantic similarity, context-aware multi-word concept matching, contradiction detection, and structured pedagogical feedback.

## Live Deployment

> Add your deployed **Streamlit Frontend** and **FastAPI Backend** URLs here once hosted (e.g., on Render or Hugging Face Spaces). Currently configured to run locally via FastAPI (`http://127.0.0.1:8000/docs`) and Streamlit (`http://localhost:8501`).

## Features

- Evaluates semantic similarity using **TF-IDF + cosine similarity** and a trained **XGBoost Regressor** model.
- Extracts and matches multi-word technical concepts (e.g., `mean squared error`, `best fit line`, `surface tension`) with synonym aliases, stemming, and negation/context validation.
- Detects factual contradictions and opposing technical claims (e.g., `supervised` vs `unsupervised`, `regression` vs `classification`, `minimize` vs `maximize`) with negative marking penalties.
- Scores responses using a **Semantic-First Rubric** (`45%` Semantic Similarity, `40%` Concept Coverage, `15%` Factual Accuracy).
- Generates 6-part **GenAI Feedback** (correct concepts, errors, missing concepts, suggested improvements, ideal model answer, and summary) using the **Google Gemini API** (with a built-in deterministic pedagogical fallback when no API key is set).
- Provides a **FastAPI** backend with REST endpoints for students, question bank management, grading, and analytics.
- Persists students, exam questions, and grading history to **SQLite** (`dataset/evalai.db`) by default, with **MySQL** support via SQLAlchemy + PyMySQL.
- Provides an interactive **Streamlit** dashboard with auto-fill from the Question Bank, automatic evaluation logging, and inline editable database tables (`st.data_editor`).

## Tech Stack

- Python
- Scikit-learn (TF-IDF, cosine similarity, Ridge, Random Forest)
- XGBoost
- Pandas, NumPy, PyArrow
- Matplotlib & Seaborn
- FastAPI & Uvicorn
- Streamlit
- SQLAlchemy & PyMySQL (SQLite / MySQL)
- Google Gemini API (`gemini-1.5-flash`, optional online feedback synthesis)
- Hugging Face Datasets (`Meyerger/ASAG2024`)

## Dataset & Benchmark Performance

The ML grading models are trained and evaluated on the [ASAG2024 dataset](https://huggingface.co/datasets/Meyerger/ASAG2024) from Hugging Face (`15,190` train, `1,899` validation, `1,899` test records):

| Model                 | MAE        | RMSE       | R2 Score   | QWK (Kappa) | 5-Fold CV R2            |
| :-------------------- | :--------: | :--------: | :--------: | :---------: | :---------------------: |
| Ridge Regression      | 0.2877     | 0.3450     | 0.1643     | 0.2331      | 0.1614 (+/- 0.0107)     |
| Random Forest         | 0.2683     | 0.3280     | 0.2445     | 0.3521      | 0.2456 (+/- 0.0065)     |
| **XGBoost Regressor** | **0.2585** | **0.3184** | **0.2882** | **0.4056**  | **0.2863 (+/- 0.0062)** |

## Project Structure

```text
EvalAI/
├── dataset/
│   ├── raw/                        # Cached train, validation, test parquet splits
│   ├── processed/                  # Cleaned parquet splits
│   └── evalai.db                   # Local SQLite database
├── models/
│   ├── baseline_model.pkl          # Trained Random Forest model
│   ├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
│   └── xgboost_model.pkl           # Trained XGBoost Regressor model
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Text_Analysis.ipynb
│   ├── 04_Feature_Engineering.ipynb
│   ├── 05_Model_Training.ipynb
│   ├── 06_Model_Evaluation.ipynb
│   ├── 07_Model_Improvement_XGBoost.ipynb
│   ├── 08_Rubric_Grading_Pipeline.ipynb
│   └── 09_Comprehensive_Evaluation.ipynb
├── reports/                        # Evaluation metrics & diagnostic plots
├── src/
│   ├── api.py                      # FastAPI backend server
│   ├── concept_extractor.py        # Multi-word concept extraction & context-aware matching
│   ├── contradiction.py            # Technical polarity & negation contradiction detector
│   ├── crud.py                     # Database CRUD operations
│   ├── data_loader.py              # ASAG2024 loader (local cache + Hugging Face)
│   ├── database.py                 # SQLAlchemy engine & session setup (SQLite / MySQL)
│   ├── evaluate.py                 # Model evaluation utilities
│   ├── features.py                 # NLP feature extraction (TF-IDF, Jaccard, length stats)
│   ├── genai_feedback.py           # 6-section GenAI & pedagogical feedback engine
│   ├── models.py                   # Baseline model training pipeline
│   ├── models_db.py                # ORM models (Student, ExamQuestion, GradingRecord)
│   ├── predict.py                  # End-to-end grading inference pipeline
│   └── rubric.py                   # Semantic-first rubric scoring & negative marking
├── app.py                          # Streamlit web UI & interactive database editor
├── requirements.txt
└── README.md
```

## How It Works

1. **Feature Extraction (`src/features.py`)**: Computes word/character statistics, Jaccard overlap, and TF-IDF cosine similarity between the student answer and the reference model answer.
2. **ML Prediction (`src/predict.py`)**: Passes the extracted NLP features into the trained XGBoost model (`models/xgboost_model.pkl`) to produce a normalized semantic score.
3. **Contradiction Detection (`src/contradiction.py`)**: Scans for opposing technical polarities and direct negations while respecting contrastive phrasing (e.g., *"Unlike classification, regression..."*).
4. **Context-Aware Concept Matching (`src/concept_extractor.py`)**: Extracts key concepts from the reference answer (filtering out question-prompt words and generic verbs) and matches them via aliases, stemming, and token overlap while ignoring negated concepts.
5. **Rubric Scoring (`src/rubric.py`)**: Combines Semantic Similarity (`45%`), Concept Coverage (`40%`), and Factual Accuracy (`15%`) with contradiction penalties and zero-gating for blank, off-topic, or fundamentally erroneous answers.
6. **Feedback & Storage (`src/genai_feedback.py`, `src/crud.py`)**: Generates structured 6-section feedback and automatically saves the evaluation to `dataset/evalai.db` (or MySQL).
7. **Serving (`src/api.py`, `app.py`)**: FastAPI exposes REST APIs and Streamlit provides the live grading dashboard and editable database tables.

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

*(If database dependencies are not yet installed in your environment, also install `sqlalchemy` and `pymysql`.)*

Optional environment variables (can be set in your shell or environment config):

```text
GEMINI_API_KEY=your_google_gemini_api_key   # Optional: enables online Gemini feedback synthesis
MYSQL_URL=mysql+pymysql://user:password@localhost:3306/evalai_db   # Optional: defaults to SQLite (dataset/evalai.db)
```

Keep API keys and database credentials out of version control. Never commit `.env` or secret keys to GitHub.

## Run the Application Locally

Start the FastAPI backend in one terminal:

```bash
python -m uvicorn src.api:app --reload --port 8000
```

Open another terminal and start the Streamlit interface:

```bash
python -m streamlit run app.py
```

- **Streamlit Dashboard (local):** http://localhost:8501
- **API Documentation (local):** http://127.0.0.1:8000/docs

### Key API Endpoints

- `GET /` — API health check and active model status
- `POST /students` | `GET /students` — Register or list students
- `POST /questions` | `GET /questions` — Create or list question bank items
- `POST /grade` — Evaluate a student submission and persist the record to the database
- `POST /evaluate` — Ad-hoc answer evaluation without saving to the database
- `GET /students/{student_id}/report` — Retrieve a student's evaluation history
- `GET /questions/{question_id}/analytics` — Retrieve score analytics for a question

## Example Questions

- What is Linear Regression and how does it predict outcomes?
- Explain the difference between Overfitting and Underfitting in Machine Learning.
- What is Gradient Descent and what is its role in model training?
- What causes the plain water drop on a flat surface to look like a dome?
- What is Exception Handling in Python and why is it used?

## Author

**Ritesh Kumar Mishra**

GitHub: https://github.com/riteshmishra16
