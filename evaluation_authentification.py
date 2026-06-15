import pickle
import random
import cv2 as cv
from deepface import DeepFace
import time
import numpy as np

import csv

start_time = time.perf_counter()

def embedding_dist(e1, e2, type):
    match type:
        case "euclidian":
            return sum((e1[i] - e2[i]) ** 2 for i in range(len(e1))) ** 0.5
        case "manhattan":
            return sum(abs(e1[i] - e2[i]) for i in range(len(e1)))
        case "cosine":
            a = np.array(e1)
            b = np.array(e2)
            return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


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
    #L2 normalisation
    e = np.asarray(embeddings[0]['embedding'])
    return e / np.linalg.norm(e)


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


with open("archive/lfw_allnames.csv", mode='r', encoding='utf-8') as csv_file:
    reader = csv.reader(csv_file)
    data_dict = dict(filter(None, reader))

data_dict = {k: int(v) for k, v in list(data_dict.items())} #convert to int the number

# for the watchlist identities, we need at least 6 images: 1 for the enrolling and 5 for the testing
# for the non watchlist identities, we need at least 5 images: 5 for testing

candidate_identities = {k: v for k, v in sorted(data_dict.items(), key=lambda item: item[1], reverse = True) if int(v) >= 6 }

identities = list(candidate_identities)[:10]


train_set = []
test_set = []
#for each identity:
#       extract 6 images
#       take the 1st:
#               detection
#               augmentation
#               embedding extraction
#               save (name, embedding) in train set
#       the 5 others:
#               detection
#               embeddings extraction
#               save (name, embedding) in test set


for identity in identities:
    for i in range(1,7):
        print(f"{identity}/{identity}_000{i}")
        img = f"archive/lfw-deepfunneled/lfw-deepfunneled/{identity}/{identity}_000{i}.jpg"

        faces = DeepFace.extract_faces(
        img_path = img,
        detector_backend = 'mtcnn',
        enforce_detection = False
        )

        face_brg = np.array(faces[0]['face'] * 255, dtype = np.uint8) #the most confident face

        if i != 1:
            test_set.append((identity , get_embedding_from_brg(face_brg)))
        else:
            train_set.append((identity , get_embedding_from_brg(face_brg)))

            augmented_faces = get_augmented_embeddings(face_brg)
            for face in augmented_faces:
                train_set.append((identity, face))


train_set_filename = 'train_auth.pkl'
test_set_filename = "test_auth.pkl"

# Open the file in "write bytes" mode ('wb')
with open(train_set_filename, 'wb') as file:
    pickle.dump(train_set, file)

print(f"train_set saved to {train_set_filename}")

with open(test_set_filename, 'wb') as file:
    pickle.dump(test_set, file)

print(f"test set saved to {test_set_filename}")


# Open the file in "read bytes" mode ('rb')
try:
    with open(train_set_filename, 'rb') as file:
        train_set = pickle.load(file)
    print("train_set loaded successfully")
except FileNotFoundError:
    print(f"{train_set_filename} not found. Starting with default data.")
    train_set = {}

try:
    with open(test_set_filename, 'rb') as file:
        test_set = pickle.load(file)
    print("Test set loaded successfully")
except FileNotFoundError:
    print(f"{test_set_filename} not found. Starting with default data.")
    test_set = {}

intra_distances = {
    "cosine" : []
}
inter_distances = {
    "cosine" : []
}
all_intra_distances_minimales = []
all_inter_distances_minimales = []

# calculer distances Intra-classe et Inter-classe
for distance_metric in ["cosine"]:
    nb_comparaisons_intra = 0
    nb_comparaisons_inter = 0
    intra_dist_sum = 0
    inter_dist_sum = 0
    max_dist_intra = -np.inf
    min_dist_inter = np.inf

    for test_identity in test_set:
        this_image_intra_distances = []
        this_image_inter_distances = {k: [] for k in identities}

        for train_identity in train_set:
            if test_identity[0] == train_identity[0]: #same person
                nb_comparaisons_intra += 1
                distance = embedding_dist(test_identity[1], train_identity[1], distance_metric)

                this_image_intra_distances.append(distance)
                intra_dist_sum += distance
                if distance > max_dist_intra:
                    max_dist_intra = distance
                intra_distances[distance_metric].append(distance)

            else:
                nb_comparaisons_inter += 1
                distance = embedding_dist(test_identity[1], train_identity[1], distance_metric)

                this_image_inter_distances[train_identity[0]].append(distance)

                inter_dist_sum += distance
                if distance < min_dist_inter:
                    min_dist_inter = distance
                inter_distances[distance_metric].append(distance)

        all_intra_distances_minimales.append(min(this_image_intra_distances))
        
        this_image_min_inter_distances = [min(id) for id in list(this_image_inter_distances.values()) if len(id) > 0]
        all_inter_distances_minimales.append(this_image_min_inter_distances)

    print(f"{distance_metric} distance:")
    print(f"Dist moy INTRA = {intra_dist_sum/nb_comparaisons_intra}, MAX dist INTRA = {max_dist_intra}")
    print(f"Dist Moy INTER = {inter_dist_sum/nb_comparaisons_inter}, MIN dist INTER = {min_dist_inter}")
    print("//////////////////////////////////")


all_inter_distances_minimales = [ i for j in all_inter_distances_minimales for i in j]

#thresholds pris entre MIN dist INTER et le maximum des all_intra_distances_minimales
# 0.37 est le meilleur
thresholds = {
    "cosine" : [0.37, 0.39, 0.41, 0.43, 0.45, 0.47, 0.57, 0.67, 0.77, 0.87, 0.97, 1.07, 1.17]
}

def classifier(claimed_id, test_embedding, distance, threshold):
    claimed_id_embeddings = [t[1] for t in train_set if t[0] == claimed_id]

    scores = [embedding_dist(test_embedding, e, distance) for e in claimed_id_embeddings]
    best = min(scores)

    AUTH_THRESHOLD = threshold

    if best < AUTH_THRESHOLD:
        return True
    return False

results = {
    "cosine" : {
        "far" : [0 for _ in range(len(thresholds["cosine"]))],
        "frr" : [0 for _ in range(len(thresholds["cosine"]))]
    }
}


for test_identity in test_set:
    test_embedding = test_identity[1]

    for claimed_identity in identities:
        for t in thresholds["cosine"]:
            
            r = classifier(claimed_identity, test_embedding, "cosine", t)
            
            if test_identity[0] == claimed_identity and not r: # proclamé bonne identité
                results["cosine"]["frr"][thresholds["cosine"].index(t)] += 1
            elif test_identity[0] != claimed_identity and r:
                results["cosine"]["far"][thresholds["cosine"].index(t)] += 1


print("COSINE")
print("Thresolds: ", thresholds["cosine"])
print("far: ", results["cosine"]["far"])
print("frr: ", results["cosine"]["frr"])


end_time = time.perf_counter()
runtime = end_time - start_time