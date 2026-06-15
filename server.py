# to access website: http://localhost:8080/

from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.parse import parse_qsl, urlparse
import json
import base64
import random
import cv2 as cv
from deepface import DeepFace
import numpy as np

import bdd

#################################################

EMBEDDINGS = bdd.get_embeddings()

# use this when database is changed
# for now just reload everything every time
def update_KNN():
    global EMBEDDINGS
    EMBEDDINGS = bdd.get_embeddings()

DISTANCE_THRESHOLD = 0.4
def embedding_dist(e1, e2):
    a = np.array(e1)
    b = np.array(e2)
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# use nearest neighbor
# if no macth return None
def get_id_and_name_from_face_embedding(embedding):
    best, best_score = None, np.inf
    for p_id, p_em in EMBEDDINGS:
        d = embedding_dist(embedding, p_em)
        if d < DISTANCE_THRESHOLD and d < best_score:
            best, best_score = p_id, d
    #print("///////////////////////////////////",best)
    if best is None:
        return None
    return (best, bdd.get_person_name(best))

#################################################

def get_img_src_from_img_bgr(img_bgr):
    _, buffer = cv.imencode('.png', img_bgr)
    return "data:image/png;base64," + base64.b64encode(buffer).decode()

cap = cv.VideoCapture(0)
def get_webcam_img_bgr():
    return cap.read()[1]

# https://stackoverflow.com/questions/31998428/opencv-python-equalizehist-colored-image
def normalize_face_brg(face_brg):
    # convert from RGB color-space to YCrCb
    ycrcb_img = cv.cvtColor(face_brg, cv.COLOR_BGR2YCrCb)

    # equalize the histogram of the Y channel
    ycrcb_img[:, :, 0] = cv.equalizeHist(ycrcb_img[:, :, 0])

    # convert back to RGB color-space from YCrCb
    return cv.cvtColor(ycrcb_img, cv.COLOR_YCrCb2BGR)

def get_embedding_from_brg(face_brg):
    embeddings = DeepFace.represent(
        img_path = normalize_face_brg(face_brg),
        model_name = 'Facenet512',
        enforce_detection = False
    )
    if len(embeddings) != 1:
        return None
    
    #L2 normalisation
    e = np.asarray(embeddings[0]['embedding'])
    return e / np.linalg.norm(e)

# data augmentation
def get_augmented_embeddings(face_brg):
    augmented_embeddings = []
    h, w = face_brg.shape[:2]
    center = (w // 2, h // 2)

    def add(img):
        em = get_embedding_from_brg(img)
        augmented_embeddings.append(em)

    # ---- Flip ----
    add(cv.flip(face_brg, 1))

    # ---- Rotations (small fixed) ----
    for angle in [-5, 5]:
        M = cv.getRotationMatrix2D(center, angle, 1.0)
        add(cv.warpAffine(face_brg, M, (w, h)))

    # ---- Brightness / contrast ----
    for alpha, beta in [(1.2, 20), (0.8, -20)]:
        bright = cv.convertScaleAbs(face_brg, alpha=alpha, beta=beta)
        add(bright)

    # ---- Zoom ----
    for scale in [0.9, 1.1]:
        M = cv.getRotationMatrix2D(center, 0, scale)
        add(cv.warpAffine(face_brg, M, (w, h)))

    # ---- Random rotation ----
    angle = random.uniform(-10, 10)
    M = cv.getRotationMatrix2D(center, angle, 1.0)
    add(cv.warpAffine(face_brg, M, (w, h)))

    return augmented_embeddings


# return recognized_people
def analyze_live_img(img_bgr):
    recognized_people = []

    face_objs = DeepFace.extract_faces(
        img_path = img_bgr,
        detector_backend = 'mtcnn',
        enforce_detection = False,
        anti_spoofing = True
    )
    
    face_objs = [f for f in face_objs if f['confidence'] >= 0.9 and f['antispoof_score'] >= 0.90]

    for face_obj in face_objs:
        print(face_obj['antispoof_score'])
        face_brg = np.array(face_obj['face'] * 255, dtype = np.uint8)

        face_embedding = get_embedding_from_brg(face_brg)

        if face_embedding is None:
            continue

        r = get_id_and_name_from_face_embedding(face_embedding)
        if r is None:
            face_id = bdd.create_person(None)
            bdd.add_embedding(
                face_id,
                face_embedding,
                face_brg
            )
            for extra_face_embedding in get_augmented_embeddings(face_brg):
                bdd.add_embedding(
                    face_id,
                    extra_face_embedding,
                    None
                )
            recognized_people.append((face_id, None))
            update_KNN()
        else:
            recognized_people.append(r)

    return recognized_people

def get_response(url, query):

    if url.path == "/":
        with open("welcome.html", 'r') as f:
            return f.read()
        
    if url.path == "/id":
        with open("identification.html", 'r') as f:
            return f.read()
        
    if url.path == "/auth":
        with open("authentication.html", 'r') as f:
            return f.read()

    if url.path == "/verify":
        claimed_id = int(query["claimed_id"])

        img_bgr = get_webcam_img_bgr()
        face_objs = DeepFace.extract_faces(
            img_path=img_bgr,
            detector_backend="mtcnn",
            enforce_detection=False,
            anti_spoofing=True
        )

        face_objs = [f for f in face_objs if f['confidence'] >= 0.9 and f['antispoof_score'] >= 0.90]

        if len(face_objs) != 1:
            return json.dumps({"status": "error", "reason": "no_face_or_multiple_faces", "live_video": get_img_src_from_img_bgr(img_bgr)})

        face = np.array(face_objs[0]["face"] * 255, dtype=np.uint8)
        emb = get_embedding_from_brg(face)

        enrolled_embeddings = bdd.get_embeddings_from_id(claimed_id)

        scores = [embedding_dist(emb, e) for e in enrolled_embeddings]
        best = min(scores)

        AUTH_THRESHOLD = 0.37

        if best < AUTH_THRESHOLD:
            result = "ACCEPT"
        else:
            result = "REFUSE"
        return json.dumps({
            "claimed_id": claimed_id,
            "confidence": best,
            "result": result,
            "live_video": get_img_src_from_img_bgr(img_bgr),
        })
    
    if url.path == "/state":
        img_bgr = get_webcam_img_bgr()
        recognized_people = analyze_live_img(img_bgr)
        return json.dumps({
            "live_video": get_img_src_from_img_bgr(img_bgr),
            "recognized_people": recognized_people,
            "unrecognized_people": [
                (
                    person_id,
                    get_img_src_from_img_bgr(
                        cv.cvtColor(person_picture, cv.COLOR_BGR2RGB)
                    )
                )
                for person_id, person_picture in bdd.get_unrecognized_people()
            ],
            "known_people": bdd.get_known_people(),
            "watch_list": bdd.get_watchlist()
        })

    if url.path == "/delete":
        ID = int(query['ID'])
        bdd.delete_person(ID)
        update_KNN()
        return ""

    if url.path == "/classify":
        ID = int(query['ID'])
        val = query['val']
        try:
            val_int = int(val)
        except ValueError:
            val_int = None

        if val_int is None:
            bdd.classify_with_name(ID, val)
        else:
            bdd.classify_with_id(ID, val_int)

        update_KNN()
        return ""

    if url.path == "/watchlist":
        ID = int(query['ID'])
        action = query['action']
        if action == 'add':
            bdd.add_to_watchlist(ID)
        else:
            bdd.del_from_watchlist(ID)

    return ""

class WebRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.do_POST()

    def do_POST(self):
        url   = urlparse(self.path)
        query = dict(parse_qsl(url.query))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(get_response(url, query).encode("utf-8"))


# this is a simple server without multithreading
if __name__ == "__main__":
    server = HTTPServer(("0.0.0.0", 8080), WebRequestHandler)
    server.serve_forever()
