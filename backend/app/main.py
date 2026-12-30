"""FastAPI backend for Product Sentiment Classification."""
import io
import json
import os
import threading
import time
from collections import Counter, defaultdict, deque
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, EmailStr, Field, field_validator
from sqlalchemy import or_
from sqlalchemy.orm import Session

from .db import User, get_db, init_db
from .ml import CLASSES, is_text, model
from .security import DUMMY_HASH, create_token, decode_token, hash_password, verify_password

MAX_ROWS = int(os.getenv("MAX_ROWS", "1000"))
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "2"))
LOGIN_LIMIT, LOGIN_WINDOW = 10, 15 * 60  # failed sign-ins allowed per username per 15 minutes


@asynccontextmanager
async def lifespan(_app):
    init_db()
    # The SBERT model takes a while to load; do it in the background so the server starts at once
    threading.Thread(target=model.load, daemon=True).start()
    yield


app = FastAPI(title="Product Sentiment Classification API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    # No X-Frame-Options: Hugging Face Spaces shows the app inside an iframe
    if not request.url.path.startswith(("/docs", "/redoc")):  # the API docs page loads its own CDN scripts
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; connect-src 'self'; object-src 'none'; base-uri 'self'")
    return response


# Failed sign-in times per username, to slow down password guessing (kept in memory)
failed_logins = defaultdict(deque)
failed_lock = threading.Lock()


def recent_failures(username):
    q = failed_logins[username.lower()]
    while q and q[0] < time.time() - LOGIN_WINDOW:
        q.popleft()
    return q


# ---------------- auth helpers ----------------
bearer = HTTPBearer(auto_error=False)


def current_user(creds: HTTPAuthorizationCredentials = Depends(bearer), db: Session = Depends(get_db)):
    if not creds:
        raise HTTPException(401, "Please sign in")
    try:
        payload = decode_token(creds.credentials)
    except Exception:
        raise HTTPException(401, "Session expired, please sign in again")
    user = db.get(User, int(payload["sub"]))
    if not user or not user.approved:
        raise HTTPException(401, "Account not active")
    return user


def admin_user(user: User = Depends(current_user)):
    if user.role != "admin":
        raise HTTPException(403, "Admins only")
    return user


# ---------------- schemas ----------------
class RegisterIn(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$")
    email: EmailStr
    password: str = Field(min_length=8, max_length=100)
    mobile: str = Field(min_length=7, max_length=20, pattern=r"^\+?[0-9 -]{7,20}$")
    address: str = Field(min_length=2, max_length=255)


class LoginIn(BaseModel):
    username: str = Field(max_length=50)
    password: str = Field(max_length=100)


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("Please type some text")
        return v


# ---------------- routes ----------------
# HEAD too: uptime monitors (e.g. UptimeRobot's free plan) check with HEAD requests
@app.api_route("/api/health", methods=["GET", "HEAD"])
def health():
    # self_check: SBERT similarity to the training machine on fixed sentences (should be about 1.0)
    return {"status": "ok", "model_ready": model.ready, "self_check": model.self_check}


@app.post("/api/auth/register")
def register(body: RegisterIn, db: Session = Depends(get_db)):
    clash = db.query(User).filter(or_(
        User.username == body.username, User.email == body.email, User.mobile == body.mobile)).first()
    if clash:
        field = "Username" if clash.username == body.username else "Email" if clash.email == body.email else "Mobile number"
        raise HTTPException(400, f"{field} already exists")
    db.add(User(username=body.username, email=body.email, password_hash=hash_password(body.password),
                mobile=body.mobile, address=body.address, role="user", approved=False))
    db.commit()
    return {"message": "Account created. An admin will approve it shortly."}


@app.post("/api/auth/login")
def login(body: LoginIn, db: Session = Depends(get_db)):
    with failed_lock:
        if len(recent_failures(body.username)) >= LOGIN_LIMIT:
            raise HTTPException(429, "Too many failed sign-ins. Please try again in 15 minutes.")
    user = db.query(User).filter_by(username=body.username).first()
    if not verify_password(body.password, user.password_hash if user else DUMMY_HASH) or not user:
        with failed_lock:
            recent_failures(body.username).append(time.time())
        raise HTTPException(401, "Invalid username or password")
    with failed_lock:
        failed_logins.pop(body.username.lower(), None)
    if not user.approved:
        raise HTTPException(403, "Your account is awaiting admin approval")
    return {"token": create_token(user.id, user.role), "user": user.to_dict()}


@app.get("/api/auth/me")
def me(user: User = Depends(current_user)):
    return user.to_dict()


@app.get("/api/admin/users")
def list_users(_: User = Depends(admin_user), db: Session = Depends(get_db)):
    return [u.to_dict() for u in db.query(User).filter_by(role="user").order_by(User.id.desc())]


@app.post("/api/admin/users/{user_id}/approve")
def approve_user(user_id: int, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if not user or user.role != "user":
        raise HTTPException(404, "User not found")
    user.approved = True
    db.commit()
    return user.to_dict()


@app.delete("/api/admin/users/{user_id}")
def remove_user(user_id: int, _: User = Depends(admin_user), db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if not user or user.role != "user":
        raise HTTPException(404, "User not found")
    db.delete(user)
    db.commit()
    return {"ok": True}


@app.post("/api/predict/text")
def predict_text(body: TextIn, _: User = Depends(current_user)):
    return {"text": body.text, **model.predict_text(body.text)}


@app.post("/api/predict/file")
def predict_file(file: UploadFile = File(...), _: User = Depends(current_user)):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(400, "Please upload a .csv file")
    raw = file.file.read(int(MAX_UPLOAD_MB * 1024 * 1024) + 1)  # never read more than the limit
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB:g} MB")
    try:
        try:
            df = pd.read_csv(io.BytesIO(raw))
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
    except Exception:
        raise HTTPException(400, "Could not read the CSV file")

    if df.empty:
        raise HTTPException(400, "The file has no rows")
    if len(df) > MAX_ROWS:
        raise HTTPException(400, f"Please upload at most {MAX_ROWS} rows at a time")
    if not any(is_text(df[c]) for c in df.columns if c != "Sentiment"):
        raise HTTPException(400, "No text column found (expected e.g. Product_Description)")

    # Only the text columns are fed to the model (see ml.preprocess_frame)
    preds, text_cols = model.predict_frame(df)
    result = df.copy()
    result.insert(0, "Sl.No", range(0, len(df)))
    result["Predicted_Sentiment"] = [p["sentiment"] for p in preds]
    counts = Counter(result["Predicted_Sentiment"])
    return {
        "filename": file.filename,
        "text_column": ", ".join(text_cols),
        "columns": list(result.columns),
        "rows": json.loads(result.to_json(orient="records")),
        "summary": {c: counts.get(c, 0) for c in CLASSES},
    }


# ---------------- serve the built React app (single-container deploys) ----------------
STATIC_DIR = os.getenv("STATIC_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist"))
if os.path.isdir(STATIC_DIR):
    app.mount("/assets", StaticFiles(directory=os.path.join(STATIC_DIR, "assets")), name="assets")

    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def spa(path: str):
        root = os.path.realpath(STATIC_DIR)
        target = os.path.realpath(os.path.join(root, path))
        if path and target.startswith(root + os.sep) and os.path.isfile(target):
            return FileResponse(target)
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))
