import cv2
import numpy as np
import os
import json
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize
import insightface
from insightface.app import FaceAnalysis

DATASET_DIR = "dataset"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading face recognition model...")
app = FaceAnalysis(providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

print("Scanning images...")
embeddings = []
image_paths = []
skipped = []

for fname in os.listdir(DATASET_DIR):
    if not fname.lower().endswith((".jpg",".jpeg",".png")):
        continue
    path = os.path.join(DATASET_DIR, fname)
    img = cv2.imread(path)
    if img is None:
        skipped.append(fname)
        continue
    faces = app.get(img)
    if len(faces) == 0:
        skipped.append(fname)
        continue
    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
    embeddings.append(face.embedding)
    image_paths.append(path)
    print("  Found face: " + fname)

if len(embeddings) == 0:
    print("No faces detected.")
    exit()

print("Faces detected: " + str(len(embeddings)))
print("Clustering faces...")
X = normalize(np.array(embeddings))
clustering = DBSCAN(eps=0.5, min_samples=1, metric="cosine")
labels = clustering.fit_predict(X)

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
print("Persons identified: " + str(n_clusters))

def confidence_score(embedding, cluster_embeddings):
    if len(cluster_embeddings) == 1:
        return 1.0
    centroid = np.mean(cluster_embeddings, axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    emb_norm = embedding / np.linalg.norm(embedding)
    similarity = float(np.dot(emb_norm, centroid))
    return round((similarity + 1) / 2, 4)

cluster_map = {}
for idx, label in enumerate(labels):
    cluster_map.setdefault(label, []).append(idx)

results = {}
for label, indices in cluster_map.items():
    folder_name = "unidentified" if label == -1 else "person_" + str(label + 1)
    folder_path = os.path.join(OUTPUT_DIR, folder_name)
    os.makedirs(folder_path, exist_ok=True)
    cluster_embeddings = [embeddings[i] for i in indices]
    results[folder_name] = []
    for idx in indices:
        src = image_paths[idx]
        dst = os.path.join(folder_path, os.path.basename(src))
        img = cv2.imread(src)
        cv2.imwrite(dst, img)
        score = confidence_score(embeddings[idx], cluster_embeddings)
        results[folder_name].append({"image": os.path.basename(src), "confidence": score})
        print("  [" + folder_name + "] " + os.path.basename(src) + " confidence: " + str(score))

report_path = os.path.join(OUTPUT_DIR, "report.json")
with open(report_path, "w") as f:
    json.dump(results, f, indent=2)

print("Done! Clusters: " + str(n_clusters))
print("Output saved to: " + OUTPUT_DIR)
print("Report saved to: " + report_path)
