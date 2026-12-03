import argparse
import webbrowser

import uvicorn

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8180)
ap.add_argument("--no-browser", action="store_true")
a = ap.parse_args()
if not a.no_browser:
    webbrowser.open(f"http://127.0.0.1:{a.port}")
uvicorn.run("editor.server:app", host="127.0.0.1", port=a.port)
