import cv2
import numpy as np
import gradio as gr
import os
from insightface.app import FaceAnalysis

# ================= INIT =================
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0)

DB_PATH = "db"
SIM_THRESHOLD = 0.35

# ================= NORMALIZATION =================
def normalize(emb):
    return emb / np.linalg.norm(emb)

# ================= PREPROCESS =================
def preprocess_image(img, max_size=1280):
    h, w = img.shape[:2]
    scale = max_size / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img

# ================= LOAD DATABASE =================
database = {}

def load_database():
    for file in os.listdir(DB_PATH):
        path = os.path.join(DB_PATH, file)

        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            img = cv2.imread(path)
            if img is None:
                continue

            faces = app.get(img)
            if len(faces) == 0:
                continue

            face = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            emb = normalize(face.embedding)

            name = os.path.splitext(file)[0]
            database[name] = emb

    print("Database loaded:", len(database))

load_database()

# ================= SIMILARITY =================
def cosine_similarity(a, b):
    return np.dot(a, b)

# ================= MAIN FUNCTION =================
def recognize_faces(image):
    if image is None:
        return None, "No image uploaded"

    img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    img = preprocess_image(img)

    faces = app.get(img)

    if len(faces) == 0:
        return image, "No faces detected"

    results = []  # store results for UI

    for i, face in enumerate(faces):
        emb = normalize(face.embedding)
        bbox = face.bbox.astype(int)

        best_match = None
        best_score = -1

        for name, db_emb in database.items():
            score = cosine_similarity(emb, db_emb)

            if score > best_score:
                best_score = score
                best_match = name

        x1, y1, x2, y2 = bbox

        if best_score > SIM_THRESHOLD:
            color = (0, 255, 0)
            results.append(f"Face {i+1}: {best_match} | Score: {best_score:.3f}")
        else:
            color = (0, 0, 255)
            results.append(f"Face {i+1}: Unknown | Score: {best_score:.3f}")

        # Draw ONLY bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Join results into readable format
    result_text = "\n".join(results)

    return img, result_text

# ================= UI =================
iface = gr.Interface(
    fn=recognize_faces,
    inputs=gr.Image(type="numpy"),
    outputs=[
        gr.Image(label="Detected Faces"),
        gr.Textbox(label="Detection Results")
    ],
    title="Face Recognition System (Clean UI)",
)

iface.launch()