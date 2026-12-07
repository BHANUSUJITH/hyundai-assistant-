"""Hyundai Automotive Assistant: FastAPI backend with a brochure RAG pipeline."""
import hashlib, hmac, os, re, secrets, sqlite3, threading, uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_DIR = Path(os.getenv("DATA_DIR", "./data")).resolve()
UPLOADS = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "app.db"
JWT_SECRET = os.getenv("JWT_SECRET") or secrets.token_hex(32)  # set JWT_SECRET so logins survive restarts
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
MAX_UPLOAD = 30 * 1024 * 1024
MIN_SCORE = 0.04  # below this the brochures are treated as not covering the question

KNOWN_MODELS = ["Grand i10 Nios", "Alcazar", "Creta", "i20", "Aura", "Venue", "Verna", "Exter",
                "Tucson", "Ioniq 5", "Kona", "Santro", "Elantra", "Santa Fe"]

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Hyundai Automotive Assistant")
_lock = threading.Lock()


# ---------- database ----------
def db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, pw_hash TEXT NOT NULL,
            salt TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS documents(
            id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
            filename TEXT NOT NULL, stored_name TEXT NOT NULL, model TEXT,
            uploaded_at TEXT NOT NULL, status TEXT NOT NULL, error TEXT, pages INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS chunks(
            id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            page INTEGER NOT NULL, text TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
        """)
        # a restart can interrupt processing; mark such rows so the user can re-upload
        c.execute("UPDATE documents SET status='failed', error='Processing was interrupted. Upload the file again.' WHERE status='processing'")


# ---------- auth ----------
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_pw(pw, salt):
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 200_000).hex()


class Creds(BaseModel):
    email: str
    password: str


def make_token(uid, email):
    exp = datetime.now(timezone.utc) + timedelta(hours=12)
    return jwt.encode({"sub": str(uid), "email": email, "exp": exp}, JWT_SECRET, algorithm="HS256")


def current_user(authorization: str = Header(default="")):
    token = authorization.removeprefix("Bearer ").strip()
    try:
        data = jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(401, "Your session has expired. Sign in again.")
    return {"id": int(data["sub"]), "email": data["email"]}


@app.post("/api/auth/register")
def register(c: Creds):
    email = c.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(400, "Enter a valid email address.")
    if len(c.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters.")
    salt = secrets.token_hex(16)
    try:
        with db() as con:
            cur = con.execute("INSERT INTO users(email,pw_hash,salt,created_at) VALUES(?,?,?,?)",
                              (email, hash_pw(c.password, salt), salt, datetime.now(timezone.utc).isoformat()))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "An account with this email already exists.")
    return {"token": make_token(cur.lastrowid, email), "email": email}


@app.post("/api/auth/login")
def login(c: Creds):
    email = c.email.strip().lower()
    row = db().execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    if not row or not hmac.compare_digest(row["pw_hash"], hash_pw(c.password, row["salt"])):
        raise HTTPException(401, "Email or password is incorrect.")
    return {"token": make_token(row["id"], email), "email": email}


@app.get("/api/auth/me")
def me(user=Depends(current_user)):
    return user


# ---------- ingestion ----------
def detect_models(text):
    found = []
    for m in KNOWN_MODELS:
        if re.search(r"(?<![\w])" + re.escape(m).replace(r"\ ", r"\s+") + r"(?![\w])", text, re.I):
            found.append(m)
    # "Grand i10 Nios" should not also count as a separate hit for shorter names
    return found


def guess_model(filename, first_pages):
    from_name = detect_models(filename)
    if from_name:
        return from_name[0]
    counts = {m: len(re.findall(re.escape(m), first_pages, re.I)) for m in KNOWN_MODELS}
    best = max(counts, key=counts.get)
    return best if counts[best] >= 3 else "Unknown"


def split_page(text, size=900, overlap=150):
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []
    out, i = [], 0
    while i < len(text):
        end = min(len(text), i + size)
        if end < len(text):  # prefer breaking at a line end
            nl = text.rfind("\n", i + size // 2, end)
            end = nl if nl > 0 else end
        out.append(text[i:end].strip())
        if end >= len(text):
            break
        i = end - overlap
    return [c for c in out if len(c) > 30]


def process_document(doc_id, path, filename, model_hint):
    con = db()
    try:
        reader = PdfReader(path)
        pages = [(p.extract_text() or "") for p in reader.pages]
        if sum(len(p.strip()) for p in pages) < 200:
            raise ValueError("No readable text found. This looks like a scanned PDF; upload a text-based brochure.")
        model = model_hint or guess_model(filename, "\n".join(pages[:4]))
        rows = [(doc_id, n, ch) for n, t in enumerate(pages, 1) for ch in split_page(t)]
        with _lock:
            con.executemany("INSERT INTO chunks(doc_id,page,text) VALUES(?,?,?)", rows)
            con.execute("UPDATE documents SET status='ready', model=?, pages=? WHERE id=?", (model, len(pages), doc_id))
            con.commit()
        rebuild_index()
    except Exception as e:  # keep the failure visible in the UI
        con.execute("UPDATE documents SET status='failed', error=? WHERE id=?", (str(e)[:300], doc_id))
        con.commit()


# ---------- retrieval ----------
class Index:
    vec, mat, meta = None, None, []


IDX = Index()


def rebuild_index():
    rows = db().execute("""SELECT c.id, c.page, c.text, d.id AS doc_id, d.filename, d.model
                           FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE d.status='ready'""").fetchall()
    if not rows:
        IDX.vec, IDX.mat, IDX.meta = None, None, []
        return
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1)
    mat = vec.fit_transform([r["text"] for r in rows])
    IDX.vec, IDX.mat, IDX.meta = vec, mat, [dict(r) for r in rows]


def search(query, k=6, model=None):
    if IDX.vec is None:
        return []
    scores = (IDX.mat @ IDX.vec.transform([query]).T).toarray().ravel()
    order = scores.argsort()[::-1]
    hits = []
    for i in order:
        m = IDX.meta[i]
        if model and (m["model"] or "").lower() != model.lower():
            continue
        if scores[i] <= 0:
            break
        hits.append({**m, "score": float(scores[i])})
        if len(hits) == k:
            break
    return hits


# ---------- chat ----------
SYSTEM = """You are a Hyundai automotive consultant. You answer using ONLY the brochure excerpts provided.

Rules:
- Never invent or estimate specifications, prices, variant names or features. If the excerpts do not state something, say clearly that the uploaded brochures do not cover it.
- Cite sources after each claim or table row with [S1], [S2] using the excerpt labels.
- For comparisons, give a markdown table (rows: engine, power/torque, transmission, safety, comfort, technology, performance where available) then a short summary. Write "Not stated in brochures" for gaps.
- For feature lists, group by Safety, Comfort, Technology, Performance, Exterior/Interior. For variant comparisons, show what each variant adds over the one below it.
- For recommendations, ask yourself what the customer needs (budget, family size, city or highway use, fuel type), recommend one option with reasons tied to the excerpts, and mention the trade-off. If the customer gave too little detail, give a provisional pick and name the one or two things you would ask.
- Keep a friendly, plain, advisory tone. No marketing language."""


class ChatIn(BaseModel):
    message: str
    history: list[dict] = []


def gather(question, history):
    prev = next((h["content"] for h in reversed(history) if h.get("role") == "user"), "")
    query = question if len(question) > 40 or not prev else f"{prev} {question}"
    models = detect_models(query)
    models = [m for m in models if not (m != "Grand i10 Nios" and "Grand i10 Nios" in models and m == "i10")]
    hits, missing = [], []
    if models:
        ready = {(m["model"] or "").lower() for m in IDX.meta}
        for m in models:
            if m.lower() not in ready:
                missing.append(m)
                continue
            hits += search(query, k=6 if len(models) < 3 else 4, model=m)
    else:
        hits = search(query, k=8)
    seen, uniq = set(), []
    for h in hits:
        if h["id"] not in seen:
            seen.add(h["id"]); uniq.append(h)
    return uniq, missing


def llm_answer(question, history, hits, missing):
    import anthropic
    ctx = "\n\n".join(f"[S{i}] {h['filename']} (model: {h['model']}, page {h['page']})\n{h['text']}"
                      for i, h in enumerate(hits, 1))
    note = f"\nNo brochure has been uploaded for: {', '.join(missing)}. Say so; do not answer from memory." if missing else ""
    past = "\n".join(f"{h['role']}: {h['content'][:600]}" for h in history[-6:])
    prompt = (f"EARLIER CONVERSATION:\n{past or '(none)'}\n\nBROCHURE EXCERPTS:\n{ctx}\n{note}\n\n"
              f"CUSTOMER QUESTION: {question}")
    r = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=1600, system=SYSTEM,
                                              messages=[{"role": "user", "content": prompt}])
    return r.content[0].text


def extractive_answer(hits, missing):
    lines = ["The AI writer is not configured (no `ANTHROPIC_API_KEY`), so these are the most relevant brochure passages:\n"]
    for i, h in enumerate(hits[:5], 1):
        snippet = re.sub(r"\s+", " ", h["text"])[:420]
        lines.append(f"**[S{i}] {h['model']}, page {h['page']}:** {snippet}…\n")
    if missing:
        lines.append(f"No brochure is uploaded for {', '.join(missing)}.")
    return "\n".join(lines)


@app.post("/api/chat")
def chat(body: ChatIn, user=Depends(current_user)):
    q = body.message.strip()
    if not q:
        raise HTTPException(400, "Type a question first.")
    if IDX.vec is None:
        return {"answer": "No brochures are indexed yet. Open **Documents** and upload a Hyundai brochure PDF to begin.", "sources": []}
    hits, missing = gather(q, body.history)
    if not hits or hits[0]["score"] < MIN_SCORE:
        extra = f" There is no brochure for {', '.join(missing)}." if missing else ""
        return {"answer": "The uploaded brochures do not contain enough information to answer that." + extra
                + " Try rephrasing, or upload a brochure that covers it.", "sources": []}
    try:
        answer = llm_answer(q, body.history, hits, missing) if os.getenv("ANTHROPIC_API_KEY") else extractive_answer(hits, missing)
    except Exception as e:
        answer = extractive_answer(hits, missing) + f"\n\n_AI answer unavailable ({type(e).__name__})._"
    sources = [{"label": f"S{i}", "document": h["filename"], "model": h["model"], "page": h["page"],
                "excerpt": re.sub(r"\s+", " ", h["text"])[:300]} for i, h in enumerate(hits, 1)]
    return {"answer": answer, "sources": sources}


# ---------- documents ----------
def doc_dict(r):
    return {k: r[k] for k in ("id", "filename", "model", "uploaded_at", "status", "error", "pages")}


@app.get("/api/documents")
def list_documents(user=Depends(current_user)):
    rows = db().execute("SELECT * FROM documents ORDER BY id DESC").fetchall()
    return [doc_dict(r) for r in rows]


@app.post("/api/documents")
async def upload(bg: BackgroundTasks, file: UploadFile = File(...), model: str = Form(""),
                 user=Depends(current_user)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted.")
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File is larger than 30 MB.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "This file is not a valid PDF.")
    stored = f"{uuid.uuid4().hex}.pdf"
    (UPLOADS / stored).write_bytes(data)
    name = Path(file.filename).name
    with db() as con:
        cur = con.execute("INSERT INTO documents(user_id,filename,stored_name,model,uploaded_at,status) VALUES(?,?,?,?,?,'processing')",
                          (user["id"], name, stored, model.strip() or None, datetime.now(timezone.utc).isoformat()))
    bg.add_task(process_document, cur.lastrowid, str(UPLOADS / stored), name, model.strip() or None)
    return {"id": cur.lastrowid, "status": "processing"}


@app.get("/api/documents/{doc_id}/file")
def view_file(doc_id: int, user=Depends(current_user)):
    r = db().execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    if not r:
        raise HTTPException(404, "Document not found.")
    return FileResponse(UPLOADS / r["stored_name"], media_type="application/pdf", filename=r["filename"],
                        content_disposition_type="inline")


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int, user=Depends(current_user)):
    con = db()
    r = con.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    if not r:
        raise HTTPException(404, "Document not found.")
    con.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
    con.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    con.commit()
    (UPLOADS / r["stored_name"]).unlink(missing_ok=True)
    rebuild_index()
    return {"ok": True}


@app.get("/api/health")
def health():
    return {"ok": True, "indexed_chunks": len(IDX.meta), "ai_enabled": bool(os.getenv("ANTHROPIC_API_KEY"))}


init_db()
rebuild_index()
app.mount("/assets", StaticFiles(directory=Path(__file__).parent.parent / "static"), name="assets")


@app.get("/")
def index_page():
    return FileResponse(Path(__file__).parent.parent / "static" / "index.html")
