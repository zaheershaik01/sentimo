"""Password hashing (PBKDF2, standard library) and JWT tokens."""
import base64
import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone

import jwt

# Never fall back to a fixed, public key: anyone could forge an admin token with it.
# Without SECRET_KEY a random key is made at start-up (sign-ins then end on every restart).
SECRET_KEY = os.getenv("SECRET_KEY") or secrets.token_urlsafe(32)
if not os.getenv("SECRET_KEY"):
    print("[WARN] SECRET_KEY is not set; using a random key. Set it before deploying.", flush=True)
TOKEN_HOURS = 12
ITERATIONS = 200_000


def hash_password(password):
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
    return f"{base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password, stored):
    try:
        salt_b64, digest_b64 = stored.split("$")
    except ValueError:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.b64decode(salt_b64), ITERATIONS)
    return hmac.compare_digest(digest, base64.b64decode(digest_b64))


def create_token(user_id, role):
    payload = {"sub": str(user_id), "role": role,
               "exp": datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS)}
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")


def decode_token(token):
    return jwt.decode(token, SECRET_KEY, algorithms=["HS256"])


# Used for unknown usernames so a sign-in takes the same time whether or not the user exists
DUMMY_HASH = hash_password(secrets.token_urlsafe(16))
