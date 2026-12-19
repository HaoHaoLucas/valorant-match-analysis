"""Input contracts shared by analyst endpoints."""
from contextlib import contextmanager, closing
from datetime import date
import re
import sqlite3
from fastapi import HTTPException
from crosswalk.store import database

MAX_INT = 2**63-1

def enum(value, choices):
    if value is None:
        return None
    key = value.strip().lower()
    if key not in choices:
        raise HTTPException(422,"Invalid filter value")
    return key

def tier_key(value):
    key = enum(value, {"vct","vcl","all"})
    return key.upper() if key and key!="all" else None

def eco_key(value):
    return enum(value, {"pistol","full_vs_full","anti_eco","force_thrifty","even_low","unknown"})

def dates(start,end):
    for value in (start,end):
        if value is not None:
            try:
                if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}",value):
                    raise ValueError
                date.fromisoformat(value)
            except ValueError:
                raise HTTPException(422,"Invalid calendar date")
    if start and end and start>end:
        raise HTTPException(422,"Invalid date range")

def stamp(path,required=True):
    try:
        st = path.stat()
    except FileNotFoundError:
        if required:
            raise HTTPException(503, f"Missing analytics input {path.name}")
        return (str(path),0,0)
    return (str(path),st.st_mtime_ns,st.st_size)

@contextmanager
def read_database():
    try:
        with closing(database()) as conn:
            yield conn
    except sqlite3.OperationalError as exc:
        raise HTTPException(503,"VLR database unavailable") from exc
