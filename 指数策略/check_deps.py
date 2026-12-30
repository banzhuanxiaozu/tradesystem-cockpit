#!/usr/bin/env python3
# -*- coding: utf-8 -*-

try:
    import flask
    print("[OK] Flask installed")
except ImportError:
    print("[ERROR] Flask not installed")

try:
    import flask_cors
    print("[OK] Flask-CORS installed")
except ImportError:
    print("[ERROR] Flask-CORS not installed")

try:
    import pandas
    print("[OK] Pandas installed")
except ImportError:
    print("[ERROR] Pandas not installed")
