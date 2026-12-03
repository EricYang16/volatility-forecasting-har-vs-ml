"""WRDS connection helper: reads WRDS_USER / WRDS_PASS from the PROCESS ENVIRONMENT only. Never store credentials in files."""
import os
import wrds


def connect():
    u, p = os.environ.get("WRDS_USER"), os.environ.get("WRDS_PASS")
    if not (u and p):
        raise RuntimeError("set WRDS_USER and WRDS_PASS in the process environment")
    return wrds.Connection(wrds_username=u, wrds_password=p)
