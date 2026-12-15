import os
import requests
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# URL FastAPI backend
# Priority: environment variable BACKEND_URL > default ngrok URL
BACKEND_URL = os.environ.get(
    "BACKEND_URL",
    "https://unvexed-kayleen-illusionistic.ngrok-free.dev"
)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", backend_url=BACKEND_URL)


@app.route("/healthz", methods=["GET"])
def healthz():
    return jsonify(status="ok", backend=BACKEND_URL)


@app.route("/api/predict", methods=["POST"])
def proxy_predict():
    """
    Terima JSON dari frontend, teruskan ke FastAPI backend,
    kembalikan respons apa adanya ke frontend.
    """
    try:
        payload = request.get_json(force=True)
        resp = requests.post(
            f"{BACKEND_URL}/predict",
            json=payload,
            timeout=15,
            headers={"ngrok-skip-browser-warning": "true"}
        )
        return jsonify(resp.json()), resp.status_code
    except requests.exceptions.ConnectionError:
        return jsonify(error="Backend tidak dapat dijangkau. Pastikan FastAPI berjalan."), 503
    except requests.exceptions.Timeout:
        return jsonify(error="Backend timeout. Coba lagi."), 504
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.route("/api/model-info", methods=["GET"])
def proxy_model_info():
    """Teruskan info model dari FastAPI ke frontend."""
    try:
        resp = requests.get(
            f"{BACKEND_URL}/model-info",
            timeout=10,
            headers={"ngrok-skip-browser-warning": "true"}
        )
        return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify(error=str(e)), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
