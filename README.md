# Face Recognition System (Upload Image)

## Overview

This project is a face recognition system built using **Python**, **OpenCV**, **InsightFace**, and **Gradio**. It identifies known individuals from a database by comparing facial embeddings extracted from an uploaded image.

---

## Features

* Upload an image for recognition.
* Detect one or multiple faces.
* Compare detected faces with the stored database.
* Display bounding boxes around detected faces.
* Show recognized names and similarity scores.
* Mark unknown individuals when no match is found.

---

## Technologies Used

* Python
* OpenCV
* InsightFace (Buffalo_L model)
* NumPy
* Gradio

---

## Project Structure

```
project/
│
├── app.py
├── requirements.txt
├── db/
│   ├── Alice.jpg
│   ├── Bob.jpg
│   ├── Charlie.jpg
│   └── David.jpg
```

---

## Database

The **db** folder stores one image for each registered person.

Example:

```
db/
    Alice.jpg
    Bob.jpg
    Charlie.jpg
    David.jpg
```

The filename is used as the person's identity.

---

## Installation

Install the required packages:

```bash
pip install opencv-python insightface onnxruntime numpy gradio
```

---

## Running the Project

Execute:

```bash
python app.py
```

Gradio will open a local web interface.

---

## Workflow

1. Load all images from the database.
2. Detect the face in each image.
3. Extract facial embeddings.
4. Upload an image.
5. Detect faces in the uploaded image.
6. Compare embeddings using cosine similarity.
7. Display the best matching identity.

---

## Recognition Process

* Face Detection
* Face Embedding Extraction
* Embedding Normalization
* Cosine Similarity Matching
* Identity Prediction

---

## Output

The application displays:

* Bounding boxes around detected faces.
* Name of the recognized individual.
* Similarity score.
* Unknown label for unmatched faces.

---

## Future Improvements

* Support multiple images per person.
* Automatic database registration.
* Face alignment.
* Better similarity threshold tuning.
* Recognition confidence visualization.
