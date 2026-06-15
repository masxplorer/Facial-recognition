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

candidate_watchlist_identities = {k: v for k, v in sorted(data_dict.items(), key=lambda item: item[1], reverse = True) if int(v) >= 6 }
candidate_non_watchlist_identities = {k: v for k, v in sorted(data_dict.items(), key=lambda item: item[1], reverse = True) if int(v) >= 5 }


watchlist_identities = list(candidate_watchlist_identities)[:10]
non_watchlist_identities = [x for x in list(candidate_non_watchlist_identities) if x not in watchlist_identities][:100]

watchlist = []
test_set = []
#for each watchlist identity:
#       extract 6 images
#       take the 1st:
#               detection
#               augmentation
#               embedding extraction
#               save (name, embedding) in watchlist
#       the 5 others:
#               detection
#               embeddings extraction
#               save (name, embedding) in test set

#for each non-watchlist identity
#       extract 5 images
#       for each image:
#               detection
#               embedding extraction
#               save (name, embedding) in test set


for identity in watchlist_identities:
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
            watchlist.append((identity , get_embedding_from_brg(face_brg)))

            augmented_faces = get_augmented_embeddings(face_brg)
            for face in augmented_faces:
                watchlist.append((identity, face))


for identity in non_watchlist_identities:
    for i in range(1,6):
        print(f"{identity}/{identity}_000{i}")
        img = f"archive/lfw-deepfunneled/lfw-deepfunneled/{identity}/{identity}_000{i}.jpg"

        faces = DeepFace.extract_faces(
        img_path = img,
        detector_backend = 'mtcnn',
        enforce_detection = False
        )

        face_brg = np.array(faces[0]['face'] * 255, dtype = np.uint8) #the most confident face
        test_set.append((identity , get_embedding_from_brg(face_brg)))


print(len(watchlist))
print(len(test_set))


watchlist_filename = 'watchlist.pkl'
test_set_filename = "test_set.pkl"

# Open the file in "write bytes" mode ('wb')
with open(watchlist_filename, 'wb') as file:
    pickle.dump(watchlist, file)

print(f"Watchlist saved to {watchlist_filename}")

with open(test_set_filename, 'wb') as file:
    pickle.dump(test_set, file)

print(f"test set saved to {test_set_filename}")


# Open the file in "read bytes" mode ('rb')
try:
    with open(watchlist_filename, 'rb') as file:
        watchlist = pickle.load(file)
    print("Watchlist loaded successfully")
except FileNotFoundError:
    print(f"{watchlist_filename} not found. Starting with default data.")
    watchlist = {}

try:
    with open(test_set_filename, 'rb') as file:
        test_set = pickle.load(file)
    print("Test set loaded successfully")
except FileNotFoundError:
    print(f"{test_set_filename} not found. Starting with default data.")
    test_set = {}

intra_distances = {
    "euclidian" : [],
    "manhattan" : [],
    "cosine" : []
}
inter_distances = {
    "euclidian" : [],
    "manhattan" : [],
    "cosine" : []
}

# calculer distances Intra-classe et Inter-classe
for distance_metric in ["euclidian", "manhattan", "cosine"]:
    nb_comparaisons_intra = 0
    nb_comparaisons_inter = 0
    intra_dist_sum = 0
    inter_dist_sum = 0
    max_dist_intra = -np.inf
    min_dist_inter = np.inf

    for test_identity in test_set:
        for watchlist_identity in watchlist:
            if test_identity[0] == watchlist_identity[0]: #same person
                nb_comparaisons_intra += 1
                distance = embedding_dist(test_identity[1], watchlist_identity[1], distance_metric)
                intra_dist_sum += distance
                if distance > max_dist_intra:
                    max_dist_intra = distance
                intra_distances[distance_metric].append(distance)

            else:
                nb_comparaisons_inter += 1
                distance = embedding_dist(test_identity[1], watchlist_identity[1], distance_metric)
                inter_dist_sum += distance
                if distance < min_dist_inter:
                    min_dist_inter = distance
                inter_distances[distance_metric].append(distance)
    
    print(f"{distance_metric} distance:")
    print(f"Dist moy INTRA = {intra_dist_sum/nb_comparaisons_intra}, MAX dist INTRA = {max_dist_intra}")
    print(f"Dist Moy INTER = {inter_dist_sum/nb_comparaisons_inter}, MIN dist INTER = {min_dist_inter}")
    print("//////////////////////////////////")


#thresholds pris entre MIN dist INTER et MAX dist INTRA
# 0.4 de cosine est le meilleur
thresholds = {
    "euclidian" : [0.73, 0.76, 0.79, 0.82, 0.91, 1.0, 1.09, 1.18, 1.27, 1.36, 1.45, 1.54],
    "manhattan" : [14, 15.5, 16.0, 16.5, 17, 18.5, 20, 21.5, 23, 24.5, 26, 27.5],
    "cosine" : [0.27, 0.37, 0.4, 0.43, 0.47, 0.57, 0.67, 0.77, 0.87, 0.97, 1.07, 1.17]
}

def classifier(test_embedding, distance, threshold):
    best, best_score = None, np.inf
    for name, watchlist_em in watchlist:
        d = embedding_dist(test_embedding, watchlist_em, distance)
        if d < threshold and d < best_score:
            best, best_score = name, d

    if best is None:
        return "unknown"
    return best

results = {
    "euclidian" : {
        "tpir" : [0 for _ in range(len(thresholds["euclidian"]))],
        "fnir" : [0 for _ in range(len(thresholds["euclidian"]))],
        "mir" : [0 for _ in range(len(thresholds["euclidian"]))],
        "fpir" : [0 for _ in range(len(thresholds["euclidian"]))]
    },
    "manhattan" : {
        "tpir" : [0 for _ in range(len(thresholds["manhattan"]))],
        "fnir" : [0 for _ in range(len(thresholds["manhattan"]))],
        "mir" : [0 for _ in range(len(thresholds["manhattan"]))],
        "fpir" : [0 for _ in range(len(thresholds["manhattan"]))]
    },
    "cosine" : {
        "tpir" : [0 for _ in range(len(thresholds["cosine"]))],
        "fnir" : [0 for _ in range(len(thresholds["cosine"]))],
        "mir" : [0 for _ in range(len(thresholds["cosine"]))],
        "fpir" : [0 for _ in range(len(thresholds["cosine"]))]
    }
}


for test_identity in test_set:
    test_embedding = test_identity[1]

    for distance_metric in ["euclidian", "manhattan", "cosine"]:
        for t in thresholds[distance_metric]:
            
            r = classifier(test_embedding, distance_metric, t)
            
            if test_identity[0] in watchlist_identities: # enregistrée dans la watchlist
                if r == test_identity[0]:
                    results[distance_metric]["tpir"][thresholds[distance_metric].index(t)] += 1
                elif r == "unknown":
                    results[distance_metric]["fnir"][thresholds[distance_metric].index(t)] += 1
                else:
                    results[distance_metric]["mir"][thresholds[distance_metric].index(t)] += 1

            elif r != "unknown":
                results[distance_metric]["fpir"][thresholds[distance_metric].index(t)] += 1

print("EUCLIDIAN")
print("tpir: ", results["euclidian"]["tpir"])
print("fnir: ", results["euclidian"]["fnir"])
print("mir: ", results["euclidian"]["mir"])
print("fpir: ", results["euclidian"]["fpir"])

print("MANHATTAN")
print("tpir: ", results["manhattan"]["tpir"])
print("fnir: ", results["manhattan"]["fnir"])
print("mir: ", results["manhattan"]["mir"])
print("fpir: ", results["manhattan"]["fpir"])

print("COSINE")
print("tpir: ", results["cosine"]["tpir"])
print("fnir: ", results["cosine"]["fnir"])
print("mir: ", results["cosine"]["mir"])
print("fpir: ", results["cosine"]["fpir"])


end_time = time.perf_counter()
runtime = end_time - start_time