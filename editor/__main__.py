import argparse
import webbrowser

import uvicorn

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8180)
ap.add_argument("--no-browser", action="store_true")
a = ap.parse_args()

from editor import server  # noqa: E402 - after argument parsing, so --help is quick

srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=a.port))
server.SERVER = srv                     # lets the Quit button stop the server
if not a.no_browser:
    webbrowser.open(f"http://127.0.0.1:{a.port}")
srv.run()
