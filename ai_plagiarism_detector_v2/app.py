from __future__ import annotations

import csv
import hashlib
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple

from flask import (
    Flask,
    flash,
    g,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    TfidfVectorizer = None
    cosine_similarity = None

BASE_DIR = Path(__file__).resolve().parent
DATABASE = BASE_DIR / "project.db"
DATASET_CSV = BASE_DIR / "dataset" / "source_texts.csv"
UPLOAD_FOLDER = BASE_DIR / "uploads"
ALLOWED_EXTENSIONS = {"txt", "py", "java", "c", "cpp", "js", "html", "css", "md"}

app = Flask(__name__)
app.config["SECRET_KEY"] = "dev-secret-key-change-me"
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)


# ---------- Database ----------

def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    db = sqlite3.connect(DATABASE)
    cur = db.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            theme TEXT NOT NULL DEFAULT 'dark',
            created_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            content_preview TEXT NOT NULL,
            input_type TEXT NOT NULL,
            plagiarism_score REAL NOT NULL,
            ai_probability REAL NOT NULL,
            prediction TEXT NOT NULL,
            closest_category TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
        """
    )
    db.commit()
    db.close()


# ---------- Helpers ----------

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_dataset() -> List[Dict[str, str]]:
    rows = []
    with open(DATASET_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["text"] = row["text"].strip()
            rows.append(row)
    return rows


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def detect_input_type(text: str) -> str:
    code_patterns = [
        r"\bdef\b", r"\bclass\b", r"\bimport\b", r"#include", r"System\.out\.println",
        r"console\.log", r"public static void main", r"\{", r"\}", r";", r"<html",
    ]
    hits = sum(bool(re.search(p, text)) for p in code_patterns)
    if hits >= 2:
        return "code"
    return "text"


def ngrams(text: str, n: int = 3) -> List[str]:
    tokens = re.findall(r"\w+", text.lower())
    return [" ".join(tokens[i:i+n]) for i in range(max(0, len(tokens)-n+1))]


def jaccard_similarity(a: str, b: str) -> float:
    set_a, set_b = set(ngrams(a, 3)), set(ngrams(b, 3))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def text_similarity(input_text: str, dataset_texts: List[str]) -> List[float]:
    if TfidfVectorizer is not None and cosine_similarity is not None:
        docs = [input_text] + dataset_texts
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(docs)
        sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
        return [float(s) for s in sims]
    return [jaccard_similarity(input_text, txt) for txt in dataset_texts]


def code_similarity(a: str, b: str) -> float:
    a_tokens = re.findall(r"\w+|\S", a)
    b_tokens = re.findall(r"\w+|\S", b)
    if not a_tokens or not b_tokens:
        return 0.0
    a_counts = Counter(a_tokens)
    b_counts = Counter(b_tokens)
    common = sum((a_counts & b_counts).values())
    total = max(len(a_tokens), len(b_tokens))
    return common / total if total else 0.0


def sentence_highlights(input_text: str, dataset_rows: List[Dict[str, str]], input_type: str) -> List[Dict[str, str]]:
    highlights = []
    input_sentences = split_sentences(input_text)
    for sentence in input_sentences[:12]:
        best = {"sentence": sentence, "similarity": 0.0, "source": "", "category": ""}
        for row in dataset_rows:
            row_sents = split_sentences(row["text"])
            for row_sent in row_sents:
                sim = code_similarity(sentence, row_sent) if input_type == "code" else jaccard_similarity(sentence, row_sent)
                if sim > best["similarity"]:
                    best = {
                        "sentence": sentence,
                        "similarity": sim,
                        "source": row["source"],
                        "category": row["category"],
                    }
        if best["similarity"] >= 0.35:
            best["similarity"] = round(best["similarity"] * 100, 2)
            highlights.append(best)
    return highlights[:6]


def ai_probability_from_matches(top_rows: List[Tuple[Dict[str, str], float]], input_type: str) -> float:
    if not top_rows:
        return 0.0
    weighted = 0.0
    total = 0.0
    for row, sim in top_rows:
        weight = sim * 100
        total += weight
        weighted += weight * (1.0 if row["type"] == "ai" else 0.15)
    score = (weighted / total) if total else 0.0
    if input_type == "code":
        score = min(0.95, 0.25 + score * 0.65)
    return round(score * 100, 2)


def analyze_content(content: str) -> Dict:
    dataset = load_dataset()
    input_type = detect_input_type(content)
    filtered = [row for row in dataset if row["content_kind"] == input_type or row["content_kind"] == "general"]
    if not filtered:
        filtered = dataset

    normalized = clean_text(content)
    texts = [clean_text(row["text"]) for row in filtered]

    if input_type == "code":
        sims = [code_similarity(normalized, txt) for txt in texts]
    else:
        sims = text_similarity(normalized, texts)

    scored = list(zip(filtered, sims))
    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:5]
    plagiarism_score = round((top[0][1] * 100) if top else 0.0, 2)
    ai_probability = ai_probability_from_matches(top, input_type)
    prediction = "Likely AI-generated" if ai_probability >= 60 else "Possibly human-written"
    closest_category = top[0][0]["category"] if top else "Unknown"
    highlights = sentence_highlights(content, [row for row, _ in top], input_type)

    top_sources = [
        {
            "source": row["source"],
            "category": row["category"],
            "type": row["type"],
            "similarity": round(sim * 100, 2),
        }
        for row, sim in top
    ]

    return {
        "input_type": input_type.title(),
        "plagiarism_score": plagiarism_score,
        "ai_probability": ai_probability,
        "prediction": prediction,
        "closest_category": closest_category,
        "top_sources": top_sources,
        "highlights": highlights,
        "content": content,
    }


def current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    db = get_db()
    return db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def login_required():
    return current_user() is not None


# ---------- Routes ----------
@app.route("/")
def home():
    if login_required():
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not email or not password:
            flash("Please enter email and password.")
            return render_template("register.html")
        db = get_db()
        try:
            db.execute(
                "INSERT INTO users (email, password_hash, theme, created_at) VALUES (?, ?, ?, ?)",
                (email, hash_password(password), "dark", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            db.commit()
            flash("Account created. Please log in.")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Email already exists.")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        db = get_db()
        user = db.execute(
            "SELECT * FROM users WHERE email = ? AND password_hash = ?",
            (email, hash_password(password)),
        ).fetchone()
        if user:
            session["user_id"] = user["id"]
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
def dashboard():
    user = current_user()
    if not user:
        return redirect(url_for("login"))
    db = get_db()
    history = db.execute(
        "SELECT * FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 10", (user["id"],)
    ).fetchall()
    return render_template("dashboard.html", user=user, history=history, result=None)


@app.route("/analyze", methods=["POST"])
def analyze():
    user = current_user()
    if not user:
        return redirect(url_for("login"))

    content = request.form.get("content", "").strip()
    file = request.files.get("file")

    if file and file.filename:
        if not allowed_file(file.filename):
            flash("Unsupported file type.")
            return redirect(url_for("dashboard"))
        filename = secure_filename(file.filename)
        save_path = UPLOAD_FOLDER / filename
        file.save(save_path)
        with open(save_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

    if not content:
        flash("Please enter text/code or upload a supported file.")
        return redirect(url_for("dashboard"))

    result = analyze_content(content)
    preview = (content[:120] + "...") if len(content) > 120 else content

    db = get_db()
    db.execute(
        """
        INSERT INTO history (user_id, content_preview, input_type, plagiarism_score, ai_probability, prediction, closest_category, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user["id"],
            preview,
            result["input_type"],
            result["plagiarism_score"],
            result["ai_probability"],
            result["prediction"],
            result["closest_category"],
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    db.commit()

    history = db.execute(
        "SELECT * FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 10", (user["id"],)
    ).fetchall()
    user = db.execute("SELECT * FROM users WHERE id = ?", (user["id"],)).fetchone()
    return render_template("dashboard.html", user=user, history=history, result=result)


@app.route("/toggle-theme")
def toggle_theme():
    user = current_user()
    if not user:
        return redirect(url_for("login"))
    new_theme = "light" if user["theme"] == "dark" else "dark"
    db = get_db()
    db.execute("UPDATE users SET theme = ? WHERE id = ?", (new_theme, user["id"]))
    db.commit()
    return redirect(url_for("dashboard"))


@app.context_processor
def inject_globals():
    return {"active_user": current_user()}


if __name__ == "__main__":
    UPLOAD_FOLDER.mkdir(exist_ok=True)
    init_db()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)