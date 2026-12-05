
Here `θ*` is a trained model's weights, and `α, β ∈ [-1, 1]` control how far we walk along each direction. The result is a **2D slice** of the full landscape — a 3D surface we can render.

**Key insight (Li et al. 2018):** If you just use random Gaussian directions, you get distorted, spiky plots. But if you **filter-normalize** the directions — scaling each filter by the norm of the corresponding trained filter — the plots become meaningful. This project implements filter normalization faithfully.

---

## ✨ Key Features

### 🏔️ 1. Interactive 3D Loss Surface
- Renders a `50 × 50` grid (2500 forward passes) as a smooth 3D surface
- Drag, zoom, rotate — Plotly handles the physics
- Color-coded by loss value (blue = low, red = high)
- Toggle between **surface** and **contour** views

### 🎯 2. Saddle Point Detection
- Computes the **Hessian** (or its diagonal approximation) at candidate points
- Detects **eigenvalues with mixed signs** — the mathematical signature of a saddle
- Marks saddles on the 3D plot with glowing markers
- Explains *why* a point is a saddle (in plain English via Gemini)

### 📉 3. Sharp vs Flat Minima Analysis
- Trains two models with the same architecture but different hyperparameters
- Measures **sharpness** (max loss within a radius ε of the minimum)
- Side-by-side 3D comparison — "this one generalizes, this one doesn't"
- Computes **Hessian trace** and **top eigenvalue** as sharpness proxies

### 🌀 4. Optimizer Trajectory Visualization
- Plots **SGD, Momentum, Adam** paths on the same landscape
- See how Adam "bounces" while SGD "crawls"
- Animate the trajectory over epochs
- Compare convergence speed and final position

### 📊 5. Live Training Dynamics
- Start a training run from the browser
- Live loss/accuracy curves update every epoch (polling)
- Logs gradient norm, learning rate schedule, epoch time
- All runs stored in SQLite for replay

### 🤖 6. Gemini AI Explanations
- Click **"Explain this plot"** on any visualization
- Gemini receives a structured summary (loss values, sharpness metric, saddle coordinates)
- Returns a 2-3 paragraph plain-English explanation
- Cached in DB to avoid re-calling the API

### 🗂️ 7. Experiment Manager
- Save every experiment with a name, timestamp, hyperparameters
- Load past experiments and compare side-by-side
- Export as JSON or share via URL

### ⚙️ 8. CPU-First Design
- Tiny MLP (2 hidden layers, 256 units) on MNIST — trains in < 30s on CPU
- Landscape grid resolution configurable (20×20 fast, 50×50 balanced, 100×100 slow)
- Background task queue so the UI never blocks
- SQLite caching for expensive computations

---

## 🎯 Why This Project Matters

**For Learning:**
Deep learning is often taught as a black box. You call `.fit()`, loss goes down, done. But *understanding* why training works — why flat minima generalize, why saddles slow down SGD, why Adam behaves differently — requires seeing the landscape. This tool makes that possible.

**For Interviews:**
When an interviewer asks "What is a sharp minimum?", you can show them. When they ask "Why does Adam converge faster?", you can plot it. This project is a **conversation starter** and a **credibility booster**.

**For Research:**
Optimization research often lives in papers, not tools. This project offers a **reproducible, extensible playground** for testing hypotheses about loss surfaces.

**For the Community:**
Most landscape visualizers are static images in papers. This is **interactive, open, and browser-based** — accessible to anyone with a laptop.

---

## 🏗️ Architecture

The application follows a clean **layered architecture**:



**Why this layering?**
- **API layer** stays thin — just parses requests and returns JSON
- **Service layer** orchestrates — calls core ML, caches results, calls Gemini
- **Core layer** is pure ML — no HTTP, no DB, fully testable
- **Data layer** handles persistence — SQLAlchemy ORM

Each layer can be tested independently. Each layer can be swapped (e.g., Flask → FastAPI, SQLite → Postgres) without touching the others.

---

## 🛠️ Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| **Backend Framework** | Flask 3.0 | Lightweight, easy to learn, perfect for practice projects |
| **ML Framework** | PyTorch 2.0 | Dynamic graphs, autograd, Hessian support |
| **Numerical** | NumPy, SciPy | Grid computation, eigenvalue decomposition |
| **ORM** | SQLAlchemy 2.0 | Clean DB models, migrations |
| **Database** | SQLite 3 | Zero-config, file-based, perfect for practice |
| **AI** | Google Gemini 1.5 Flash | Fast, cheap, good at explanations |
| **Frontend** | React 18 + Vite | Fast HMR, modern tooling |
| **Styling** | Tailwind CSS 3 | Utility-first, dark theme easy |
| **Charts** | Plotly.js | Best-in-class 3D surface rendering |
| **HTTP Client** | Axios | Interceptors, clean API |
| **Routing** | React Router 6 | Standard SPA routing |
| **State** | React Context + hooks | No Redux needed for this scope |

**No GPU required.** Everything runs on CPU. Models are intentionally tiny.

---

## 🖼️ Visualization Gallery

*(Reference: these are the visualizations the app produces)*

| Visualization | Description |
|--------------|-------------|
| **3D Loss Surface** | Smooth terrain, colored by loss, rotatable |
| **2D Contour Map** | Top-down view, like a topographic map |
| **Saddle Marker** | Red glowing sphere at a saddle point |
| **Sharp vs Flat** | Two surfaces side-by-side, one spiky, one smooth |
| **Optimizer Paths** | Three colored lines winding down the surface |
| **Training Curve** | Loss and accuracy vs epoch, live-updating |

---

## 🔬 Core Concepts Explained

### What is a Local Minimum?
A point where the gradient is zero and all nearby points have higher loss. The model "gets stuck" here during gradient descent.

### What is a Saddle Point?
A point where the gradient is zero, but it's a minimum in some directions and a maximum in others. Imagine a mountain pass — you can go down two ways and up two ways. High-dimensional landscapes are **full** of saddles, and they slow down SGD dramatically.

### What is a Sharp Minimum?
A minimum where the loss rises **rapidly** as you move away. The Hessian has **large eigenvalues**. Models in sharp minima often **generalize poorly** — small distribution shifts cause big loss jumps.

### What is a Flat Minimum?
A minimum where the loss rises **slowly** as you move away. The Hessian has **small eigenvalues**. Models in flat minima often **generalize well** — this is the basis of many regularization techniques.

### What is Filter Normalization?
When comparing two models, you can't just walk in random directions — the scale of each filter differs. Li et al. proposed scaling each random direction by the norm of the corresponding trained filter. This makes the visualization **scale-invariant** and meaningful.

### What is the Hessian?
The matrix of second derivatives of the loss with respect to parameters. Its eigenvalues tell you the **curvature** in each direction. Positive eigenvalues = bowl shape. Negative = hill. Mixed = saddle.

---

## ⚙️ How It Works

### Step 1: Train a Model
- User picks architecture (MLP or tiny CNN), optimizer, learning rate
- Backend trains on MNIST for N epochs
- Metrics logged per epoch to SQLite
- Final weights saved to disk

### Step 2: Generate Directions
- Pick two random directions `δ` and `η` from a Gaussian
- **Filter-normalize** both using the trained model's filter norms
- These define the plane we'll slice the landscape along

### Step 3: Compute the Grid
- For `α, β` in `[-1, 1]` with step `0.04` (i.e., 50×50 grid)
- Set `θ = θ* + α·δ + β·η`
- Evaluate `L(θ)` — one forward pass per grid point
- Store all 2500 loss values in SQLite

### Step 4: Render
- Frontend fetches the grid via `/api/landscape/{id}`
- Plotly renders it as a 3D surface
- User can rotate, zoom, hover for exact loss values

### Step 5: Analyze
- Saddle detection: compute Hessian at grid minima, check eigenvalue signs
- Sharpness: measure loss increase within radius `ε`
- Gemini: send stats to API, get explanation back

---

## 🗄️ Database Schema

Seven tables power the app:

```sql
-- 1. Experiments: top-level grouping
CREATE TABLE experiments (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    model_type TEXT,
    optimizer TEXT,
    learning_rate REAL,
    batch_size INTEGER,
    epochs INTEGER,
    status TEXT,  -- 'pending', 'running', 'done', 'failed'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Training runs: one per training execution
CREATE TABLE training_runs (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER REFERENCES experiments(id),
    final_loss REAL,
    final_accuracy REAL,
    duration_seconds REAL,
    started_at TIMESTAMP,
    finished_at TIMESTAMP
);

-- 3. Metric logs: epoch-by-epoch metrics
CREATE TABLE metric_logs (
    id INTEGER PRIMARY KEY,
    training_run_id INTEGER REFERENCES training_runs(id),
    epoch INTEGER,
    train_loss REAL,
    train_accuracy REAL,
    val_loss REAL,
    val_accuracy REAL,
    gradient_norm REAL,
    learning_rate REAL
);

-- 4. Landscape points: the 2D grid
CREATE TABLE landscape_points (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER REFERENCES experiments(id),
    alpha REAL,
    beta REAL,
    loss REAL
);

-- 5. Saddle points: detected saddles
CREATE TABLE saddle_points (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER REFERENCES experiments(id),
    alpha REAL,
    beta REAL,
    loss REAL,
    positive_eigenvalues INTEGER,
    negative_eigenvalues INTEGER,
    hessian_trace REAL
);

-- 6. Model artifacts: saved weights
CREATE TABLE model_artifacts (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER REFERENCES experiments(id),
    weights_path TEXT,
    config_json TEXT
);

-- 7. Gemini insights: cached AI explanations
CREATE TABLE gemini_insights (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER REFERENCES experiments(id),
    insight_type TEXT,  -- 'landscape', 'saddle', 'sharpness'
    prompt_hash TEXT,
    response_text TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

# 1. Clone the repo
git clone https://github.com/<your-username>/loss-landscape-explorer.git
cd loss-landscape-explorer

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r backend/requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env — add your GEMINI_API_KEY

# 5. Initialize database
python -m backend.database.init_db

# 6. Seed demo data
python -m backend.database.seed_db

# 7. Run backend
python backend/app.py
# → Backend running on http://localhost:5000

# 1. Navigate to frontend
cd frontend

# 2. Install dependencies
npm install

# 3. Configure environment
cp .env.example .env
# Edit .env — VITE_API_URL=http://localhost:5000

# 4. Run dev server
npm run dev
# → Frontend running on http://localhost:5173