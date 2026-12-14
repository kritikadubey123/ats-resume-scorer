# ATS Resume Scorer

A web app that scores how well a resume matches a job description and returns actionable feedback. Built with FastAPI + Streamlit; spaCy, RapidFuzz and Sentence-Transformers for matching, and the Groq API (`openai/gpt-oss-120b`) to extract structured data from resumes and job descriptions.

## What it does

1. Upload a resume (PDF / DOCX) and optionally paste a job description.
2. The backend extracts the text, and an LLM (gpt-oss-120b via Groq) turns it into structured JSON: skills, experience, projects, education.
3. It scores the resume across five components and, if a JD is given, compares the two.
4. You get an overall ATS score, a per-component breakdown, matched/missing keywords and rule-based feedback.
5. Analyses are saved per user (Supabase) so you can revisit them, and any report can be exported as a PDF.

## How the score works

| Component | Max points |
|---|---|
| Formatting / structure | 20 |
| Keywords | 25 |
| Content quality (action verbs, quantified results) | 25 |
| Skill validation (skills backed by a project or job) | 15 |
| ATS compatibility | 15 |

The components are combined as 40% skills + keywords, 30% content, 15% formatting, 15% ATS compatibility, with penalties when many JD keywords are missing.

**JD match** = 60% keyword overlap (alias normalisation + RapidFuzz fuzzy matching) + 40% semantic similarity (cosine similarity of `all-MiniLM-L6-v2` embeddings).

## Tech stack

- **Frontend:** Streamlit
- **Backend:** FastAPI (Python)
- **NLP:** spaCy (`en_core_web_md`), Sentence-Transformers (`all-MiniLM-L6-v2`), RapidFuzz
- **LLM:** Groq API, model `openai/gpt-oss-120b` (structured extraction)
- **Auth + database:** Supabase (JWT-verified requests, REST API)
- **PDF report export:** WeasyPrint + Jinja2
- **Tests:** pytest (LLM, embeddings and database are mocked, so the suite runs offline)

## Project structure

```
ATS_SCORER/
├── backend/         FastAPI app: routes, auth, scoring/matching services
├── frontend/        Streamlit app
├── tests/           pytest suite
├── eval/            Offline TF-IDF vs. embedding comparison script
├── requirements.txt
├── requirements-dev.txt
└── .env.example     Template for environment variables
```

## Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/kritikadubey123/ats-resume-scorer.git
cd ats-resume-scorer
python -m venv venv
source venv/bin/activate         # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

WeasyPrint needs system libraries on Linux:

```bash
# Fedora
sudo dnf install -y cairo pango gdk-pixbuf2 libffi

# Debian / Ubuntu
sudo apt install -y libcairo2 libpango-1.0-0 libpangoft2-1.0-0 libffi-dev
```

### 3. Configure environment variables

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Fill in `.env`:

- **Supabase:** `SUPABASE_URL`, `SUPABASE_KEY` (service role), `SUPABASE_ANON_KEY` and `SUPABASE_JWT_SECRET` from Project Settings → API.
- **Groq:** `GROQ_API_KEY` from [console.groq.com](https://console.groq.com).

`.env` is git-ignored. Never commit real keys.

### 4. Run the backend

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

The API is at `http://localhost:8000` (interactive docs at `/docs`).

### 5. Run the frontend

In a new terminal with the venv activated:

```bash
streamlit run frontend/streamlit_app.py
```

The app opens at `http://localhost:8501`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest                       # runs offline in a few seconds
python -m pytest --cov=backend         # with coverage
```

The suite covers the Groq response parser (valid / fenced / chatty / invalid JSON, retry logic), keyword matching, semantic similarity, the scoring functions, JWT auth and the API routes. No model download or API key is needed because those pieces are replaced with fakes.

## Offline evaluation

`eval/eval_matching.py` compares a plain TF-IDF keyword baseline against MiniLM embeddings for ranking relevant resumes above irrelevant ones (ROC-AUC and top-1 accuracy):

```bash
python eval/eval_matching.py                  # bundled illustrative set
python eval/eval_matching.py my_pairs.json    # your own labelled pairs
```

## Deployment

### Option 1: Docker Compose (local or VPS)

Ensure `.env` is filled in from `.env.example`, then build and run both services:

```bash
docker compose up --build -d
```

- Frontend: `http://localhost:8501`
- Backend: `http://localhost:8000` (health check at `/api/v1/health`)

### Option 2: Render Blueprint (`render.yaml`)

1. Push the repository to GitHub.
2. In Render, choose **New + -> Blueprint** and select the repo (`render.yaml` defines both `ats-resume-backend` and `ats-resume-frontend`).
3. Fill in the prompted environment variables (`GROQ_API_KEY`, `SUPABASE_URL`, `SUPABASE_KEY`, `SUPABASE_ANON_KEY`, `SUPABASE_JWT_SECRET`, `BACKEND_URL`, `FRONTEND_URL`, `ALLOWED_ORIGINS`, `AUTH_REDIRECT_URL`).

### Option 3: Streamlit Community Cloud (frontend) + Docker host (backend)

1. Deploy the backend using `Dockerfile.backend` (Render, Railway, Fly.io, or Cloud Run) with `GROQ_API_KEY`, `SUPABASE_*`, and `ALLOWED_ORIGINS=<your-streamlit-url>`.
2. Deploy `frontend/streamlit_app.py` on Streamlit Community Cloud using `requirements-frontend.txt` (or `requirements.txt`), and paste `frontend/.streamlit/secrets.toml.example` into **App Settings -> Secrets** with your live backend URL and Supabase keys.

### Supabase OAuth checklist (for production)

If using Google sign-in, add your deployed frontend URL (e.g. `https://your-app.example.com`) to **Supabase -> Authentication -> URL Configuration -> Redirect URLs** and set `AUTH_REDIRECT_URL` to match.

## Limitations

- Grammar and location-privacy checks are not wired into the scoring pipeline yet; those components currently use default (no-penalty) values.
- Scoring weights are hand-tuned heuristics, not learned from hiring outcomes.
- Resumes are sent to the Groq API for extraction, so don't upload documents you can't share with a third-party LLM provider.
