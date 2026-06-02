"""
app_ml.py — Flask web interface for the cable ML classifier.
"""

import base64
import json
import os
import queue
import sqlite3
import sys
import tempfile
import threading
import uuid
from datetime import datetime, timedelta

from flask import Flask, Response, jsonify, render_template, request, send_file, stream_with_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__)

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
DB_PATH     = os.path.join(BASE_DIR, "data.db")
SPLITS      = ["train", "val"]
LABELS      = ["good", "bad"]
MEDIA_EXTS  = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
MEDIA_TYPES = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
    ".gif": "image/gif",  ".webp": "image/webp",  ".bmp": "image/bmp",
}

_train_lock    = threading.Lock()
_train_running = False
_train_queue   = queue.Queue()


# ── Database ──────────────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS inspections (
                id          TEXT PRIMARY KEY,
                filename    TEXT,
                result      TEXT,
                confidence  REAL,
                model_name  TEXT,
                created_at  TEXT
            );
            CREATE TABLE IF NOT EXISTS alert_configs (
                id             TEXT PRIMARY KEY,
                name           TEXT,
                threshold      REAL,
                window_minutes INTEGER DEFAULT 60,
                is_active      INTEGER DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS recipes (
                id            TEXT PRIMARY KEY,
                name          TEXT,
                model_name    TEXT,
                epochs        INTEGER,
                batch_size    INTEGER,
                learning_rate REAL,
                created_at    TEXT
            );
        """)
        conn.commit()


init_db()


# ── Helpers ───────────────────────────────────────────────────────────────────

def allowed(filename):
    return os.path.splitext(filename)[1].lower() in MEDIA_EXTS


def dataset_counts():
    counts = {}
    for split in SPLITS:
        for label in LABELS:
            path = os.path.join(DATASET_DIR, split, label)
            os.makedirs(path, exist_ok=True)
            counts[f"{split}_{label}"] = len([f for f in os.listdir(path) if allowed(f)])
    return counts


def model_meta():
    meta_path = os.path.join(MODELS_DIR, "model_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    return None


# ── Core ──────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    return jsonify({"counts": dataset_counts(), "model": model_meta(), "training": _train_running})


# ── Dashboard / Stats ─────────────────────────────────────────────────────────

@app.route("/api/stats")
def api_stats():
    days  = int(request.args.get("days", 7))
    since = (datetime.now() - timedelta(days=days)).isoformat()
    with get_db() as conn:
        rows = conn.execute("SELECT result FROM inspections WHERE created_at >= ?", (since,)).fetchall()
    total  = len(rows)
    passes = sum(1 for r in rows if r["result"] == "GOOD")
    ds     = dataset_counts()
    return jsonify({
        "total":      total,
        "pass_count": passes,
        "fail_count": total - passes,
        "pass_rate":  round(passes / total * 100, 1) if total > 0 else 0,
        "dataset":    sum(ds.values()),
    })


@app.route("/api/stats/trend")
def api_stats_trend():
    days   = int(request.args.get("days", 7))
    now    = datetime.now()
    result = []
    for i in range(days - 1, -1, -1):
        day_start = (now - timedelta(days=i)).replace(hour=0, minute=0, second=0, microsecond=0)
        day_end   = day_start + timedelta(days=1)
        with get_db() as conn:
            rows = conn.execute(
                "SELECT result FROM inspections WHERE created_at >= ? AND created_at < ?",
                (day_start.isoformat(), day_end.isoformat())
            ).fetchall()
        total  = len(rows)
        passes = sum(1 for r in rows if r["result"] == "GOOD")
        result.append({
            "day":       day_start.strftime("%b %d"),
            "total":     total,
            "pass_rate": round(passes / total * 100, 1) if total > 0 else None,
        })
    return jsonify(result)


# ── Records ───────────────────────────────────────────────────────────────────

@app.route("/api/records")
def api_records():
    limit   = int(request.args.get("limit", 100))
    verdict = request.args.get("verdict", "")
    search  = request.args.get("search", "")
    query   = "SELECT * FROM inspections WHERE 1=1"
    params  = []
    if verdict == "PASS":
        query += " AND result = 'GOOD'"
    elif verdict == "FAIL":
        query += " AND result != 'GOOD'"
    if search:
        query += " AND filename LIKE ?"
        params.append(f"%{search}%")
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    with get_db() as conn:
        rows = conn.execute(query, params).fetchall()
    return jsonify([dict(r) for r in rows])


# ── Traceability ──────────────────────────────────────────────────────────────

@app.route("/api/traceability/<identifier>")
def api_traceability(identifier):
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM inspections WHERE filename LIKE ? ORDER BY created_at DESC",
            (f"%{identifier}%",)
        ).fetchall()
    if not rows:
        return jsonify({"error": "No records found"}), 404
    records = [dict(r) for r in rows]
    total   = len(records)
    passes  = sum(1 for r in records if r["result"] == "GOOD")
    return jsonify({
        "identifier":        identifier,
        "total_inspections": total,
        "pass_count":        passes,
        "fail_count":        total - passes,
        "last_seen":         records[0]["created_at"] if records else None,
        "records":           records,
    })


# ── Alerts ────────────────────────────────────────────────────────────────────

@app.route("/api/alerts/configs", methods=["GET", "POST", "DELETE"])
def api_alert_configs():
    if request.method == "POST":
        data     = request.get_json(force=True) or {}
        alert_id = uuid.uuid4().hex
        with get_db() as conn:
            conn.execute("INSERT INTO alert_configs VALUES (?,?,?,?,?)",
                (alert_id, data.get("name", "Alert"),
                 float(data.get("threshold", 80)),
                 int(data.get("window_minutes", 60)), 1))
            conn.commit()
        return jsonify({"id": alert_id})
    if request.method == "DELETE":
        with get_db() as conn:
            conn.execute("DELETE FROM alert_configs WHERE id = ?", (request.args.get("id"),))
            conn.commit()
        return jsonify({"ok": True})
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM alert_configs").fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/alerts/check")
def api_alerts_check():
    with get_db() as conn:
        configs = conn.execute("SELECT * FROM alert_configs WHERE is_active = 1").fetchall()
    triggered = []
    for cfg in configs:
        since = (datetime.now() - timedelta(minutes=cfg["window_minutes"])).isoformat()
        with get_db() as conn:
            rows = conn.execute("SELECT result FROM inspections WHERE created_at >= ?", (since,)).fetchall()
        total = len(rows)
        if total == 0:
            continue
        passes    = sum(1 for r in rows if r["result"] == "GOOD")
        pass_rate = passes / total * 100
        if pass_rate < cfg["threshold"]:
            triggered.append({
                "name":       cfg["name"],
                "threshold":  cfg["threshold"],
                "actual":     round(pass_rate, 1),
                "total":      total,
                "window_min": cfg["window_minutes"],
            })
    return jsonify(triggered)


# ── Recipes ───────────────────────────────────────────────────────────────────

@app.route("/api/recipes", methods=["GET", "POST", "DELETE"])
def api_recipes():
    if request.method == "POST":
        data      = request.get_json(force=True) or {}
        recipe_id = uuid.uuid4().hex
        with get_db() as conn:
            conn.execute("INSERT INTO recipes VALUES (?,?,?,?,?,?,?)",
                (recipe_id, data.get("name", "Recipe"),
                 data.get("model", "efficientnet_b0"),
                 int(data.get("epochs", 15)), int(data.get("batch", 16)),
                 float(data.get("lr", 0.001)), datetime.now().isoformat()))
            conn.commit()
        return jsonify({"id": recipe_id})
    if request.method == "DELETE":
        with get_db() as conn:
            conn.execute("DELETE FROM recipes WHERE id = ?", (request.args.get("id"),))
            conn.commit()
        return jsonify({"ok": True})
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM recipes ORDER BY created_at DESC").fetchall()
    return jsonify([dict(r) for r in rows])


# ── Algorithms ────────────────────────────────────────────────────────────────

@app.route("/api/algorithms")
def api_algorithms():
    meta = model_meta()
    if not meta:
        return jsonify([])
    return jsonify([{
        "name":         meta.get("model_name", "unknown"),
        "val_accuracy": meta.get("val_accuracy"),
        "trained_at":   meta.get("trained_at"),
        "classes":      meta.get("class_to_idx", {}),
        "input_size":   meta.get("input_size"),
        "is_active":    True,
    }])


# ── Dataset ───────────────────────────────────────────────────────────────────

@app.route("/api/upload", methods=["POST"])
def api_upload():
    label = request.form.get("label", "").lower()
    split = request.form.get("split", "auto").lower()
    if label not in LABELS:
        return jsonify({"error": "Label must be 'good' or 'bad'"}), 400
    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "No images provided"}), 400
    saved = 0
    for i, file in enumerate(files):
        if not file.filename or not allowed(file.filename):
            continue
        chosen = "val" if (split == "auto" and i % 5 == 4) else (split if split in SPLITS else "train")
        dest = os.path.join(DATASET_DIR, chosen, label)
        os.makedirs(dest, exist_ok=True)
        ext = os.path.splitext(file.filename)[1].lower()
        file.save(os.path.join(dest, f"{uuid.uuid4().hex}{ext}"))
        saved += 1
    return jsonify({"saved": saved, "counts": dataset_counts()})


@app.route("/api/dataset")
def api_dataset():
    items = []
    for split in SPLITS:
        for label in LABELS:
            path = os.path.join(DATASET_DIR, split, label)
            os.makedirs(path, exist_ok=True)
            for fname in sorted(os.listdir(path)):
                if allowed(fname):
                    items.append({"split": split, "label": label, "filename": fname})
    return jsonify({"items": items, "total": len(items), "counts": dataset_counts()})


@app.route("/api/dataset/image/<split>/<label>/<filename>")
def api_dataset_image(split, label, filename):
    if split not in SPLITS or label not in LABELS:
        return "Not found", 404
    path = os.path.join(DATASET_DIR, split, label, filename)
    if not os.path.isfile(path):
        return "Not found", 404
    return send_file(path)


@app.route("/api/dataset/delete", methods=["POST"])
def api_dataset_delete():
    data     = request.get_json(force=True) or {}
    split    = data.get("split")
    label    = data.get("label")
    filename = data.get("filename")
    if split not in SPLITS or label not in LABELS:
        return jsonify({"error": "Invalid split or label"}), 400
    path = os.path.join(DATASET_DIR, split, label, filename)
    if not os.path.isfile(path):
        return jsonify({"error": "File not found"}), 404
    os.remove(path)
    return jsonify({"message": f"Deleted {filename}", "counts": dataset_counts()})


# ── Training ──────────────────────────────────────────────────────────────────

@app.route("/api/train", methods=["POST"])
def api_train_start():
    global _train_running
    with _train_lock:
        if _train_running:
            return jsonify({"error": "Training is already running"}), 400
    for label in LABELS:
        path = os.path.join(DATASET_DIR, "train", label)
        n = len([f for f in os.listdir(path) if allowed(f)]) if os.path.isdir(path) else 0
        if n == 0:
            return jsonify({"error": f"No training images for '{label}'. Upload some first."}), 400
    data       = request.get_json(force=True) or {}
    epochs     = max(1, int(data.get("epochs", 10)))
    batch      = max(1, int(data.get("batch", 16)))
    model_name = data.get("model", "efficientnet_b0")
    lr         = float(data.get("lr", 1e-3))

    def run():
        global _train_running
        _train_running = True
        while not _train_queue.empty():
            _train_queue.get_nowait()
        def emit(obj):
            _train_queue.put(obj)
        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim
            from torch.utils.data import DataLoader
            from torchvision import datasets
            from train import build_model, get_transforms, INPUT_SIZE

            emit({"type": "log", "msg": f"Model: {model_name} | Epochs: {epochs} | Batch: {batch} | LR: {lr}"})
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            emit({"type": "log", "msg": f"Device: {device}"})
            train_tf, val_tf = get_transforms()
            train_ds = datasets.ImageFolder(os.path.join(DATASET_DIR, "train"), transform=train_tf)
            val_dir  = os.path.join(DATASET_DIR, "val")
            val_has  = any(
                len([f for f in os.listdir(os.path.join(val_dir, lb)) if allowed(f)]) > 0
                for lb in LABELS if os.path.isdir(os.path.join(val_dir, lb))
            )
            val_ds = datasets.ImageFolder(val_dir, transform=val_tf) if val_has else train_ds
            if not val_has:
                emit({"type": "log", "msg": "No val images — using train set for validation."})
            emit({"type": "log", "msg": f"Train: {len(train_ds)} | Val: {len(val_ds)} | Classes: {train_ds.class_to_idx}"})
            train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True,  num_workers=0)
            val_loader   = DataLoader(val_ds,   batch_size=batch, shuffle=False, num_workers=0)
            model     = build_model(model_name, num_classes=len(train_ds.classes)).to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=lr)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
            best_val_acc = 0.0
            os.makedirs(MODELS_DIR, exist_ok=True)
            model_path = os.path.join(MODELS_DIR, "best_model.pth")
            for epoch in range(1, epochs + 1):
                model.train()
                t_loss, t_correct, t_total = 0.0, 0, 0
                for imgs, labels in train_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    optimizer.zero_grad()
                    out  = model(imgs)
                    loss = criterion(out, labels)
                    loss.backward()
                    optimizer.step()
                    t_loss    += loss.item() * imgs.size(0)
                    t_correct += out.max(1)[1].eq(labels).sum().item()
                    t_total   += imgs.size(0)
                model.eval()
                v_loss, v_correct, v_total = 0.0, 0, 0
                import torch as _torch
                with _torch.no_grad():
                    for imgs, labels in val_loader:
                        imgs, labels = imgs.to(device), labels.to(device)
                        out  = model(imgs)
                        loss = criterion(out, labels)
                        v_loss    += loss.item() * imgs.size(0)
                        v_correct += out.max(1)[1].eq(labels).sum().item()
                        v_total   += imgs.size(0)
                train_loss = t_loss / t_total
                train_acc  = t_correct / t_total
                val_loss   = v_loss / v_total
                val_acc    = v_correct / v_total
                scheduler.step()
                is_best = val_acc > best_val_acc
                if is_best:
                    best_val_acc = val_acc
                    _torch.save(model.state_dict(), model_path)
                emit({"type": "epoch", "epoch": epoch, "total": epochs,
                      "train_loss": round(train_loss, 4), "train_acc": round(train_acc * 100, 1),
                      "val_loss": round(val_loss, 4), "val_acc": round(val_acc * 100, 1), "best": is_best})
            meta = {"model_name": model_name, "class_to_idx": train_ds.class_to_idx,
                    "input_size": INPUT_SIZE, "val_accuracy": round(best_val_acc * 100, 2),
                    "trained_at": datetime.now().isoformat(timespec="seconds")}
            with open(os.path.join(MODELS_DIR, "model_meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            emit({"type": "done", "val_accuracy": round(best_val_acc * 100, 1), "model": model_name})
        except Exception as exc:
            emit({"type": "error", "msg": str(exc)})
        finally:
            _train_running = False

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"started": True})


@app.route("/api/train/stream")
def api_train_stream():
    def generate():
        while True:
            try:
                msg = _train_queue.get(timeout=30)
                yield f"data: {json.dumps(msg)}\n\n"
                if msg["type"] in ("done", "error"):
                    break
            except queue.Empty:
                yield 'data: {"type":"ping"}\n\n'
    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ── Predict ───────────────────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not os.path.exists(os.path.join(MODELS_DIR, "model_meta.json")):
        return jsonify({"error": "No trained model found. Train one first."}), 400
    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify({"error": "No image provided"}), 400
    if not allowed(file.filename):
        return jsonify({"error": "Unsupported image type"}), 400
    file_data = file.read()
    img_b64   = base64.b64encode(file_data).decode()
    ext       = os.path.splitext(file.filename)[1].lower()
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(file_data)
        tmp_path = tmp.name
    try:
        from predict import load_model, predict as ml_predict
        model, idx_to_class, meta = load_model(MODELS_DIR)
        label, confidence, all_probs = ml_predict(tmp_path, model, idx_to_class)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    with get_db() as conn:
        conn.execute("INSERT INTO inspections VALUES (?,?,?,?,?,?)",
            (uuid.uuid4().hex, file.filename, label, confidence,
             meta.get("model_name"), datetime.now().isoformat()))
        conn.commit()
    return jsonify({
        "result":       label,
        "confidence":   round(confidence, 1),
        "all_probs":    all_probs,
        "model":        meta.get("model_name"),
        "val_accuracy": meta.get("val_accuracy"),
        "image_data":   img_b64,
        "media_type":   MEDIA_TYPES.get(ext, "image/jpeg"),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(debug=False, host="0.0.0.0", port=port)
