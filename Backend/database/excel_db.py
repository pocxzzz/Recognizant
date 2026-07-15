"""
Excel-backed "database" for Recognizant.
Uses openpyxl directly (fast, no pandas dependency needed) to read/write
users.xlsx and image_log.xlsx.
"""
import os
from datetime import datetime
from openpyxl import Workbook, load_workbook

from config import USERS_XLSX, LOG_XLSX


def _ensure_workbook(path, headers):
    if not os.path.exists(path):
        wb = Workbook()
        ws = wb.active
        ws.append(headers)
        wb.save(path)


def init_db():
    _ensure_workbook(USERS_XLSX, ["username", "password_hash", "face_label", "created_at"])
    _ensure_workbook(LOG_XLSX, ["username", "image_path", "top_matches", "description", "timestamp"])


# ---------- Users ----------

def add_user(username, password_hash, face_label):
    wb = load_workbook(USERS_XLSX)
    ws = wb.active
    ws.append([username, password_hash, face_label, datetime.now().isoformat()])
    wb.save(USERS_XLSX)


def get_user(username):
    wb = load_workbook(USERS_XLSX, read_only=True)
    ws = wb.active
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] == username:
            return dict(zip(headers, row))
    return None


def get_user_by_face_label(face_label):
    wb = load_workbook(USERS_XLSX, read_only=True)
    ws = wb.active
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    for row in ws.iter_rows(min_row=2, values_only=True):
        if str(row[2]) == str(face_label):
            return dict(zip(headers, row))
    return None


def username_exists(username):
    return get_user(username) is not None


def next_face_label():
    """Face labels must be small ints for cv2.face LBPH recognizer."""
    wb = load_workbook(USERS_XLSX, read_only=True)
    ws = wb.active
    labels = [row[2] for row in ws.iter_rows(min_row=2, values_only=True) if row[2] is not None]
    return (max(labels) + 1) if labels else 1


# ---------- Scan / image log ----------

def log_scan(username, image_path, top_matches, description):
    wb = load_workbook(LOG_XLSX)
    ws = wb.active
    ws.append([username, image_path, str(top_matches), description, datetime.now().isoformat()])
    wb.save(LOG_XLSX)


def get_history(username, limit=20):
    wb = load_workbook(LOG_XLSX, read_only=True)
    ws = wb.active
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    rows = [dict(zip(headers, row)) for row in ws.iter_rows(min_row=2, values_only=True) if row[0] == username]
    return rows[-limit:][::-1]
