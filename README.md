# Recognizant

Fully offline image-recognition web app: face-recognition login, photo/camera
scanning with similar-image search, and an information page describing the
scanned image. Excel is used as the database.

## Tech choices (all offline, no API keys)

- **Face recognition**: OpenCV Haar cascade (detection) + LBPH recognizer
  (identification) — no `dlib`/`face_recognition` package needed.
- **Similar image search**: color histogram + shape (Hu moments) feature
  vectors compared with cosine similarity against an indexed dataset folder.
- **Image description**: rule-based analysis (dominant colors, brightness,
  face presence, best dataset-category match). Optional upgrade to BLIP
  captioning if you later install `torch`/`transformers` (see
  `Backend/vision/captioning.py`).
- **Database**: Excel files (`Backend/database/users.xlsx`,
  `Backend/database/image_log.xlsx`) via `openpyxl`.

## Setup

```bash
cd Recognizant/Backend
pip install -r requirements.txt
```

## Adding the Kaggle dataset (for "similar images")

Download a general-purpose image dataset from Kaggle, e.g. **"Caltech-256
Image Dataset"**, and extract its category folders into:

```
Backend/data/sample_dataset/
  airplanes/
    img001.jpg
  cars/
    img001.jpg
  ...
```

Then build the search index (run again any time you change the dataset):

```bash
cd Recognizant/Backend
python vision/index_builder.py
```

## Running

```bash
cd Recognizant/Backend
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Using it

1. **Sign up** (`/signup.html`): enter a username + password, start the
   webcam, capture face samples, then create the account.
2. **Log in** (`/login.html`): use username/password, or switch to the
   "Face Recognition" tab and scan your face.
3. **Main interface** (`/main.html`): upload a photo or capture one via
   webcam. Similar images from the indexed dataset are shown below. Click
   "Proceed to Information" to continue.
4. **Information interface** (`/information.html`): shows a generated
   description of the scanned image.

## Notes

- If the "Similar Images" section is empty, you haven't built the dataset
  index yet — see the section above.
- Camera capture requires the browser to be given webcam permission, and
  (outside of `localhost`) generally requires HTTPS.
- All scan history is logged per-user in `Backend/database/image_log.xlsx`.
