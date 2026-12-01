"""Monitoring UI only: GET / serves the page, GET /state returns daemon state.
Read-only — the listener's real output is the event stream."""

import threading

from flask import Flask, jsonify, render_template

from sttd import state

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/state")
def get_state():
    return jsonify(state.snapshot())


def start_in_thread(host: str, port: int) -> threading.Thread:
    t = threading.Thread(
        target=lambda: app.run(host=host, port=port, debug=False, use_reloader=False),
        daemon=True,
    )
    t.start()
    return t
