# Anime-Cartoon-Identifier

A beginner-friendly Flask web application powered by **Gemini AI (`gemini-3.5-flash-lite`)**, **Pillow**, and **Pydantic** that identifies anime characters, cartoon characters, series, and animation styles from uploaded images.

## Features

- Drag-and-drop image upload (`JPG`, `JPEG`, `PNG`, `WEBP`, up to 12 MB) with live preview.
- In-memory Pillow processing: verifies image integrity, fixes EXIF orientation, resizes to `1024 × 1024`, and strips EXIF/GPS/hidden metadata.
- Structured Pydantic JSON output from Gemini AI with 15 required fields (`clues` through `greeting`).
- Embedded YouTube clip player directly inside the webpage plus a **20-Second Animated Mini-Episode** tab.
- Whitish & sakura pink glassmorphism UI with anime background artwork.

## Setup & Run (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.
