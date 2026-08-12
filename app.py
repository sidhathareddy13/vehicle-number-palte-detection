# ==========================================
# FINAL WORKING ANPR PROJECT - app.py
# Supports:
# ✅ Live Camera Detection
# ✅ Image Upload Detection
# ✅ Auto Save to Database
# ✅ Duplicate Prevention
# ==========================================

from flask import Flask, render_template, request, Response
import cv2
import pytesseract
import os
import re
import sqlite3
from datetime import datetime

# ---------------- APP CONFIG ----------------
app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute('''
        CREATE TABLE IF NOT EXISTS history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plate_text TEXT,
        timestamp TEXT
        )
    ''')

    conn.commit()
    conn.close()

init_db()

# ---------------- CAMERA ----------------
camera = cv2.VideoCapture(0)
last_saved_plate = None

# ---------------- PLATE PROCESSING ----------------
def process_frame(frame):

    global last_saved_plate

    if frame is None:
        return frame, ""

    frame = cv2.resize(frame, (800,600))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray,11,17,17)

    edged = cv2.Canny(gray,30,200)

    contours,_ = cv2.findContours(edged,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours,key=cv2.contourArea,reverse=True)[:10]

    plate_text = ""

    for contour in contours:

        peri = cv2.arcLength(contour,True)
        approx = cv2.approxPolyDP(contour,0.02*peri,True)

        if len(approx) >= 4:

            x,y,w,h = cv2.boundingRect(approx)

            if w < 80 or h < 30:
                continue

            plate_roi = gray[y:y+h , x:x+w]

            thresh = cv2.adaptiveThreshold(
                plate_roi,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11,
                2
            )

            config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'

            text = pytesseract.image_to_string(thresh,config=config)

            plate_text = text.strip().upper()
            plate_text = re.sub(r'[^A-Z0-9]', '', plate_text)

            print("Detected Plate:",plate_text)

            # -------- SAVE TO DATABASE --------
            if plate_text and plate_text != last_saved_plate:

                conn = sqlite3.connect("database.db")
                conn.execute(
                    "INSERT INTO history (plate_text,timestamp) VALUES (?,?)",
                    (plate_text,datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                )
                conn.commit()
                conn.close()

                last_saved_plate = plate_text

            # Draw rectangle
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),3)

            cv2.putText(
                frame,
                plate_text,
                (x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,0),
                2
            )

            break

    return frame, plate_text


# ---------------- VIDEO STREAM ----------------
def generate_frames():

    while True:

        success,frame = camera.read()

        if not success:
            break

        frame,_ = process_frame(frame)

        ret,buffer = cv2.imencode('.jpg',frame)

        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


# ---------------- ROUTES ----------------
@app.route("/",methods=["GET","POST"])
def index():

    conn = sqlite3.connect("database.db")
    cur = conn.cursor()

    cur.execute(
        "SELECT plate_text,timestamp FROM history ORDER BY id DESC LIMIT 10"
    )

    history = cur.fetchall()

    conn.close()

    plate_text = ""

    # -------- IMAGE UPLOAD --------
    if request.method == "POST":

        file = request.files.get("image")

        if file and file.filename != "":

            path = os.path.join(app.config["UPLOAD_FOLDER"],file.filename)
            file.save(path)

            img = cv2.imread(path)

            if img is None:
                return "Image not loaded"

            frame,plate_text = process_frame(img)

            cv2.imwrite(path,frame)

    return render_template(
        "index.html",
        text = plate_text,
        history = history
    )


@app.route("/video")
def video():

    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)