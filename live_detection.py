import cv2
import numpy as np
import gradio as gr
import os
from insightface.app import FaceAnalysis
from collections import deque

# ================= INIT =================
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0)

DB_PATH = "db"
SIM_THRESHOLD = 0.35

# ================= NORMALIZE =================
def normalize(emb):
    return emb / np.linalg.norm(emb)

# ================= LOAD DATABASE =================
database = {}

def load_database():
    for file in os.listdir(DB_PATH):
        path = os.path.join(DB_PATH, file)

        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            img = cv2.imread(path)
            faces = app.get(img)

            if len(faces) == 0:
                continue

            emb = normalize(faces[0].embedding)
            name = os.path.splitext(file)[0]
            database[name] = emb

load_database()

# ================= TRACK CLASS =================
class Track:
    def __init__(self, track_id, bbox, emb):
        self.id = track_id
        self.bbox = bbox
        self.embeddings = deque(maxlen=5)
        self.embeddings.append(emb)

    def update(self, bbox, emb):
        self.bbox = bbox
        self.embeddings.append(emb)

    def get_avg_embedding(self):
        return normalize(np.mean(self.embeddings, axis=0))

# ================= IOU =================
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])

    return inter / (areaA + areaB - inter + 1e-6)

# ================= MATCH =================
def match_identity(emb):
    best_name = None
    best_score = -1

    for name, db_emb in database.items():
        score = np.dot(emb, db_emb)

        if score > best_score:
            best_score = score
            best_name = name

    if best_score > SIM_THRESHOLD:
        return best_name, best_score
    return "Unknown", best_score

# ================= MAIN FUNCTION =================
def process_frame(image, state):
    if image is None:
        return None, state, "No frame"

    img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if state is None:
        state = {"tracks": [], "next_id": 0}

    tracks = state["tracks"]
    next_id = state["next_id"]

    faces = app.get(img)

    detections = []
    for face in faces:
        bbox = face.bbox.astype(int)
        emb = normalize(face.embedding)
        detections.append((bbox, emb))

    # update tracks
    for det_bbox, det_emb in detections:
        matched = False
        for t in tracks:
            if iou(t.bbox, det_bbox) > 0.3:
                t.update(det_bbox, det_emb)
                matched = True
                break

        if not matched:
            tracks.append(Track(next_id, det_bbox, det_emb))
            next_id += 1

    results = []

    for t in tracks:
        avg_emb = t.get_avg_embedding()
        name, score = match_identity(avg_emb)

        x1, y1, x2, y2 = t.bbox

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        results.append(f"Track {t.id}: {name} ({score:.2f})")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    state["tracks"] = tracks
    state["next_id"] = next_id

    return img, state, "\n".join(results)

# ================= UI =================
with gr.Blocks() as demo:
    state = gr.State()

    cam = gr.Image(sources=["webcam"], type="numpy", label="Webcam")

    out_img = gr.Image(label="Output")
    out_text = gr.Textbox(label="Results")

    cam.stream(
        fn=process_frame,
        inputs=[cam, state],
        outputs=[out_img, state, out_text]
    )

demo.launch()