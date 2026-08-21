# AgriVision — Step-by-Step Build Guide

A beginner-friendly crop-scanning app: a farmer takes/uploads a photo of a leaf,
the photo is sent to **Google Gemini's vision model**, and the app shows:

- disease / pest / deficiency diagnosis with confidence %
- symptoms & likely causes
- a prioritized prevention/treatment action plan
- a **chart** comparing projected yield if treated vs. left untreated

```
agrivision/
├── backend/
│   ├── app.py            ← Flask API, calls Gemini
│   ├── requirements.txt
│   └── .env.example      ← copy to .env and add your key
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js          ← camera capture + Chart.js
└── README.md   (this file)
```

---

## 0. How it actually works (read this first)

Instead of training your own image-classification model from scratch (which
needs thousands of labeled photos, GPUs, and days of work — hard for a
hackathon), this project sends the photo straight to **Gemini's multimodal
API**. Gemini has already "seen" enormous amounts of plant/agriculture
imagery and text, so it can reason about a leaf photo directly and answer in
plain language. This is why you don't need a dataset to get a working demo
today. A dataset only becomes relevant if you later want to train your own
offline model — see Step 7 (optional).

Flow:

```
Camera / Upload (browser)
        │  photo (JPEG)
        ▼
Flask backend  ──POST /api/analyze──▶  Gemini API (gemini-2.5-flash)
        │                                     │
        │◀── strict JSON (diagnosis, steps, yield curve) ──┘
        ▼
Browser renders diagnosis card + prevention list + Chart.js line chart
```

**Why a backend at all, instead of calling Gemini directly from JavaScript?**
Because your API key would be visible in the browser's source code for
anyone to steal and use on your bill. The Flask server keeps the key on the
server side only — the browser never sees it. Never put an API key inside
`script.js` or any frontend file.

---

## 1. Install prerequisites

You need:
- **Python 3.10+** — check with `python --version` (or `python3 --version`)
- A modern browser (Chrome/Edge recommended for camera access)
- (Optional but nice) VS Code with the "Live Server" extension to run the frontend

---

## 2. Get your Gemini API key

1. Go to **https://aistudio.google.com/app/apikey**
2. Sign in with a Google account
3. Click **Create API key** → choose "Create key in new project" if you don't have one
4. Copy the key (looks like `AIzaSy...`)

This is free to start, with a generous daily rate limit — plenty for a demo.
**Never commit this key to GitHub or paste it into frontend code.**

---

## 3. Set up the backend

```bash
cd agrivision/backend

# create an isolated Python environment
python -m venv venv

# activate it
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# install dependencies
pip install -r requirements.txt

# create your real .env file from the template
cp .env.example .env      # Windows: copy .env.example .env
```

Open `.env` and paste your key:

```
GEMINI_API_KEY=AIzaSy_your_real_key_here
```

Run the server:

```bash
python app.py
```

You should see Flask start on `http://127.0.0.1:5000`. Test it's alive by
opening `http://127.0.0.1:5000/api/health` in your browser — you should see
`{"status": "ok", ...}`.

**Troubleshooting**
- `GEMINI_API_KEY is not set` → you forgot to create/fill `.env`, or you're
  running `app.py` from the wrong folder (must be inside `backend/`).
- `404 model not found` → Google occasionally renames models. Open
  `app.py`, find `MODEL_NAME = "gemini-2.5-flash"`, and swap it for whatever
  is current at https://ai.google.dev/gemini-api/docs/models.

---

## 4. Run the frontend

The frontend is plain HTML/CSS/JS — no build step needed.

**Easiest option:** just double-click `frontend/index.html` to open it in
your browser. If your browser blocks camera access on a `file://` page, use
one of these instead:

- **VS Code**: right-click `index.html` → "Open with Live Server"
- **Python's built-in server**:
  ```bash
  cd agrivision/frontend
  python -m http.server 5500
  ```
  then open `http://localhost:5500`

Make sure `backend/app.py` is still running in its own terminal at the same time —
you need **both** running simultaneously (backend on :5000, frontend on :5500 or opened directly).

---

## 5. Try it

1. Allow camera access when prompted (or click **Upload photo instead**)
2. Point at a plant leaf and click **Capture & Analyze**
3. Wait a few seconds — the photo is sent to Gemini
4. You'll see: diagnosis card, symptoms/causes tags, the yield chart, and a
   numbered action plan

If something goes wrong, the red error banner explains what to check
(usually: backend not running, or missing/invalid API key).

---

## 6. Understanding `app.py` (the important part)

Two things make the whole app reliable for beginners:

**A structured prompt.** `SYSTEM_INSTRUCTION` tells Gemini to act like an
agronomist and exactly what to evaluate (crop ID, disease, symptoms, causes,
prevention steps, a two-scenario yield curve).

**A response schema.** `RESPONSE_SCHEMA` forces Gemini's reply into a fixed
JSON shape (`response_mime_type="application/json"` +
`response_schema=...`). This means you never have to parse messy free text —
the frontend just reads `data.disease_name`, `data.prevention_measures`,
etc. This single technique (schema-constrained output) is the trick that
makes LLM APIs usable in real apps instead of just chatbots.

If you want to change what the app asks for (e.g. add a "estimated cost to
treat" field), edit both `SYSTEM_INSTRUCTION` and `RESPONSE_SCHEMA` in
`app.py`, then update `script.js`'s `renderResults()` to display the new field.

---

## 7. (Optional / stretch goal) Train your own model with a dataset

Gemini alone is enough for a working hackathon demo. If your project wants
to *also* show a classic ML pipeline (e.g. for a "we trained our own model"
slide, or to run fully offline), here's the standard beginner path:

**Dataset:** [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease)
on Kaggle — ~54,000 labeled leaf images across 38 crop/disease classes
(tomato, potato, corn, apple, grape, etc.). Widely used in tutorials, free,
CSV-free (just labeled folders of images).

Minimal transfer-learning script outline (Python, TensorFlow/Keras):

```python
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models

IMG_SIZE = (224, 224)
train_ds = tf.keras.utils.image_dataset_from_directory(
    "PlantVillage/train", image_size=IMG_SIZE, batch_size=32
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    "PlantVillage/val", image_size=IMG_SIZE, batch_size=32
)
class_names = train_ds.class_names  # e.g. ["Tomato_Early_blight", "Tomato_healthy", ...]

base = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
base.trainable = False  # transfer learning: reuse pretrained features

model = models.Sequential([
    layers.Rescaling(1.0, offset=0),  # preprocess_input handles scaling
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(len(class_names), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=10)
model.save("crop_disease_model.keras")
```

You'd then swap `app.py`'s Gemini call for `model.predict(...)` on that
route, or run both and compare — a good talking point for judges ("here's
the zero-shot LLM approach, and here's a classic fine-tuned CNN"). Training
this properly (data splits, augmentation, more epochs, GPU) is its own
multi-hour project — keep it as a stretch goal, not the demo's critical path.

---

## 8. Deploying so others can use it (optional)

- **Backend**: any host that runs Python — Render, Railway, Fly.io, or a
  free-tier VM all work. Set `GEMINI_API_KEY` as an environment variable in
  the host's dashboard (never hard-code it). Update `MODEL_NAME` if needed.
- **Frontend**: any static host — GitHub Pages, Netlify, Vercel. Change
  `API_BASE` at the top of `script.js` to your deployed backend's URL.
- Enable CORS only for your deployed frontend's exact origin in `app.py`
  (`CORS(app, origins=["https://your-frontend-url"])`) once you're past
  local testing — the wide-open `CORS(app)` here is fine for a local demo only.

---

## 9. Honesty note for your presentation

Be upfront with judges: the yield-percentage curves are **AI-generated
educational estimates** from Gemini's reasoning over the photo, not a
scientifically validated agronomic model (that would require weather data,
soil data, crop growth-stage models, and historical yield records). Framing
it as "a decision-support estimate" rather than "a scientific prediction" is
both accurate and still a genuinely useful, novel demo.
