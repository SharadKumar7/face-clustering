# Face Clustering System

A computer vision system that automatically identifies and groups images of the same individual across diverse lighting conditions, angles, and facial expressions.

## How It Works
1. Loads all images from the dataset folder
2. Detects faces using InsightFace (buffalo_l model)
3. Extracts 512-dimensional face embeddings
4. Clusters embeddings using DBSCAN algorithm
5. Assigns confidence scores to each image
6. Saves grouped images into person folders with a JSON report

## Tech Stack
- Python 3.11
- InsightFace (face detection + recognition)
- scikit-learn (DBSCAN clustering)
- OpenCV (image processing)
- NumPy

## Setup & Run

### Install dependencies
```bash
pip install insightface onnxruntime scikit-learn opencv-python numpy Pillow
```

### Run
```bash
python3.11 main.py
```

## Input
Place all unorganized images inside the `dataset/` folder.

## Output
- `output/person_1/`, `output/person_2/` ... folders, each containing photos of the same individual
- `output/report.json` — confidence score for each image

## Sample Output
```json
{
  "person_1": [
    { "image": "photo1.jpg", "confidence": 1.0 }
  ],
  "person_2": [
    { "image": "photo2.jpg", "confidence": 0.9714 },
    { "image": "photo3.jpg", "confidence": 0.9714 }
  ]
}
```
