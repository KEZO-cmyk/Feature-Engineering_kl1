import sys
import os

# Tambahkan root client ke path agar app.py bisa diimport
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import app

# Vercel memanggil 'app' sebagai WSGI handler
