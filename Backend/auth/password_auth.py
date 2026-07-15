import hashlib
import secrets


def hash_password(password, salt=None):
    """Simple salted SHA-256 hash. Stored as 'salt$hash' in Excel."""
    if salt is None:
        salt = secrets.token_hex(8)
    digest = hashlib.sha256((salt + password).encode("utf-8")).hexdigest()
    return f"{salt}${digest}"


def verify_password(password, stored_hash):
    try:
        salt, _ = stored_hash.split("$", 1)
    except (ValueError, AttributeError):
        return False
    return hash_password(password, salt) == stored_hash
