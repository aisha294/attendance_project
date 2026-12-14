import base64, datetime, hashlib, os, sys, time, uuid
import tkinter as tk
import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(HERE)); sys.path.insert(0, os.getcwd())
from utils import BAND, LIVE_ROI_SIZE, STABLE_FRAMES, load_model, load_roster, recognize_roi, warp_card

LOG_CSV = "outputs/attendance_log.csv"
LOGO = os.path.join(HERE, "logo.png")
SECRET = "change-me"
ROTATE_SEC = 15
CARD_TIMEOUT = 45
SHOW_SEC = 6
CAMERA = None
ONE_STUDENT_PER_DEVICE = False
DEVICE = format(uuid.getnode(), "x")

BLUE, DEEP, INK, BG, SOFT = "#0622EA", "#060F4A", "#111111", "#F3F5FF", "#DDE3FF"
GREEN, RED, WHITE, GREY = "#13A35B", "#E5484D", "#FFFFFF", "#6B7280"
FONT = "Segoe UI"
ACTIVE = {"lecture": None}


def sign(lecture, window):
    return hashlib.sha256(f"{SECRET}|{lecture}|{window}".encode()).hexdigest()[:10]

def make_token(lecture):
    w = int(time.time() // ROTATE_SEC)
    return f"ATT|{lecture}|{w}|{sign(lecture, w)}"

def check_token(text):
    p = text.split("|")
    if len(p) != 4 or p[0] != "ATT" or not p[2].isdigit() or p[3] != sign(p[1], int(p[2])):
        return None, "Invalid QR"
    if int(time.time() // ROTATE_SEC) - int(p[2]) > 1:
        return None, "QR expired, scan the one on the screen now"
    return p[1], ""


def load_log():
    if os.path.exists(LOG_CSV):
        return pd.read_csv(LOG_CSV, dtype=str, encoding="utf-8-sig")
    return pd.DataFrame(columns=["lecture", "code", "name_en", "time", "device"])

def record(lecture, student):
    log = load_log()
    lec = log[log.lecture == lecture]
    if (lec.code == student.code).any():
        return "already recorded in this lecture"
    if ONE_STUDENT_PER_DEVICE and (lec.device == DEVICE).any():
        return "this device already recorded another student"
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log.loc[len(log)] = [lecture, student.code, student.name_en, now, DEVICE]
    os.makedirs("outputs", exist_ok=True)
    log.to_csv(LOG_CSV, index=False, encoding="utf-8-sig")
    return None


def to_photo(img, width=None):
    if width:
        img = cv2.resize(img, (width, img.shape[0] * width // img.shape[1]), interpolation=cv2.INTER_AREA)
    return tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", img)[1]))

def logo(parent, width, bg):
    lbl = tk.Label(parent, bg=bg)
    if os.path.exists(LOGO):
        lbl.photo = to_photo(cv2.imread(LOGO), width); lbl.config(image=lbl.photo)
    return lbl

def button(parent, text, command, fill=BLUE, fg=WHITE, hover=DEEP):
    b = tk.Label(parent, text=text, bg=fill, fg=fg, font=(FONT, 12, "bold"), padx=22, pady=12, cursor="hand2")
    b.bind("<Button-1>", lambda e: command())
    b.bind("<Enter>", lambda e: b.config(bg=hover))
    b.bind("<Leave>", lambda e: b.config(bg=fill))
    return b

def open_camera():
    global CAMERA
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if os.name == "nt" else [cv2.CAP_ANY]
    options = [CAMERA] if CAMERA else [(i, b) for b in backends for i in range(4)]
    for index, backend in options:
        cap = cv2.VideoCapture(index, backend)
        frames = [cap.read()[1] for _ in range(15)] if cap.isOpened() else []
        if len(frames) and frames[0] is not None and frames[-1] is not None \
                and not np.array_equal(frames[3], frames[-1]):
            print("camera:", index, "backend:", backend)
            CAMERA = (index, backend)
            return cap
        cap.release()
    print("no working camera found")
    return cv2.VideoCapture()

def guide_rect(frame, scale=1.9):
    h, w = frame.shape[:2]
    rw, rh = min(int(LIVE_ROI_SIZE[0] * scale), w - 20), min(int(LIVE_ROI_SIZE[1] * scale), h - 20)
    x1, y1 = (w - rw) // 2, (h - rh) // 2
    return x1, y1, x1 + rw, y1 + rh

def card_frame(cards, row_index=None):
    r = cards.sample(1).iloc[0] if row_index is None else cards.iloc[row_index]
    quad = np.array(r.quad.split(), np.float32).reshape(4, 2)
    big = cv2.resize(warp_card(cv2.imread(f"data/images/test/{r.image}"), quad), None, fx=1.9, fy=1.9)
    frame = np.full((720, 1280, 3), 40, np.uint8)
    x1, y1, x2, y2 = guide_rect(frame)
    ox = int((x1 + x2) / 2 - (BAND[0] + BAND[1]) / 2 * 1.9)
    oy = int((y1 + y2) / 2 - (BAND[2] + BAND[3]) / 2 * 1.9)
    crop = big[max(-oy, 0):, max(-ox, 0):][:720 - max(oy, 0), :1280 - max(ox, 0)]
    frame[max(oy, 0):max(oy, 0) + crop.shape[0], max(ox, 0):max(ox, 0) + crop.shape[1]] = crop
    return frame


def doctor_window(root, lecture):
    ACTIVE["lecture"] = lecture
    win = tk.Toplevel(root, bg=DEEP); win.title(lecture)
    top = tk.Frame(win, bg=DEEP); top.pack(fill="x", padx=28, pady=(22, 10))
    tk.Label(top, text="LIVE LECTURE", bg=DEEP, fg="#8EA0FF", font=(FONT, 10, "bold")).pack(anchor="w")
    tk.Label(top, text=lecture, bg=DEEP, fg=WHITE, font=(FONT, 26, "bold")).pack(anchor="w")
    card = tk.Frame(win, bg=WHITE, padx=18, pady=18); card.pack(padx=28)
    img = tk.Label(card, bg=WHITE); img.pack()
    bar = tk.Canvas(win, height=6, width=416, bg="#1B2670", highlightthickness=0); bar.pack(pady=(14, 4))
    timer = tk.Label(win, bg=DEEP, fg="#8EA0FF", font=(FONT, 10)); timer.pack()
    count = tk.Label(win, bg=DEEP, fg=WHITE, font=(FONT, 40, "bold")); count.pack(pady=(10, 0))
    tk.Label(win, text="students present", bg=DEEP, fg="#8EA0FF", font=(FONT, 11)).pack(pady=(0, 24))
    state = {"window": None}

    def tick():
        w = int(time.time() // ROTATE_SEC)
        if w != state["window"]:
            qr = cv2.QRCodeEncoder.create().encode(make_token(lecture))
            qr = cv2.resize(cv2.copyMakeBorder(qr, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255),
                            (380, 380), interpolation=cv2.INTER_NEAREST)
            img.photo = to_photo(qr); img.config(image=img.photo)
            state["window"] = w
        count.config(text=str((load_log().lecture == lecture).sum()))
        left = ROTATE_SEC - time.time() % ROTATE_SEC
        bar.delete("all"); bar.create_rectangle(0, 0, 416 * left / ROTATE_SEC, 6, fill=BLUE, width=0)
        timer.config(text=f"new code in {int(left) + 1} s")
        win.after(500, tick)
    tick()


def student_window(root, roster, W, cards):
    win = tk.Toplevel(root, bg=BG)
    win.title("Student check-in")

    head = tk.Frame(win, bg=BG)
    head.pack(fill="x", padx=24, pady=(18, 10))
    logo(head, 64, BG).pack(side="left")
    tk.Label(head, text="Check in", bg=BG, fg=INK,
             font=(FONT, 20, "bold")).pack(side="left", padx=12)

    steps = tk.Frame(head, bg=BG)
    steps.pack(side="right")
    pills = [
        tk.Label(steps, text=t, font=(FONT, 10, "bold"), padx=14, pady=6)
        for t in ("1  Scan QR", "2  Show card")
    ]
    for p in pills:
        p.pack(side="left", padx=4)

    cam = tk.Label(win, bg=INK, highlightthickness=3,
                   highlightbackground=BLUE)
    cam.pack(padx=24)

    info = tk.Label(win, bg=BG, fg=INK, font=(FONT, 15, "bold"))
    info.pack(pady=(10, 0))

    banner = tk.Label(win, font=(FONT, 13, "bold"), pady=12)
    banner.pack(fill="x", padx=24, pady=(12, 8))

    mode_frame = tk.Frame(win, bg=BG)
    mode_frame.pack(fill="x", padx=24, pady=(0, 20))

    s = {
        "mode": None,
        "cap": None,
        "lecture": None,
        "last": None,
        "count": 0,
        "pause": 0,
        "demo": None,
        "deadline": 0
    }
    detector = cv2.QRCodeDetector()
    codes = roster.code.tolist()
    cards = cards.reset_index(drop=True)

    def say(text, color=SOFT, fg=INK):
        banner.config(text=text, bg=color, fg=fg)

    def set_step(i):
        for k, p in enumerate(pills):
            p.config(bg=BLUE if k == i else SOFT,
                     fg=WHITE if k == i else GREY)

    def show_modes():
        mode_frame.pack(fill="x", padx=24, pady=(0, 20))
        for child in mode_frame.winfo_children():
            child.destroy()

        button(mode_frame, "Scan with Camera", start_camera).pack(fill="x", pady=(0, 8))
        button(
            mode_frame,
            "Choose a Card from Test Dataset",
            open_dataset_picker,
            fill=SOFT,
            fg=BLUE,
            hover="#C7D0FF"
        ).pack(fill="x")

    def start_camera():
        if not ACTIVE["lecture"]:
            say("Start the lecture from the doctor screen first", RED, WHITE)
            return

        cap = open_camera()
        if not cap.isOpened():
            cap.release()
            say("Camera is not available. Choose a card from the test dataset.", RED, WHITE)
            return

        s.update(
            mode="camera", cap=cap, lecture=None, last=None,
            count=0, pause=0, demo=None
        )
        mode_frame.pack_forget()
        set_step(0)
        say("Point the camera at the QR on the doctor's screen")
        loop()

    def open_dataset_picker():
        if not ACTIVE["lecture"]:
            say("Start the lecture from the doctor screen first", RED, WHITE)
            return
        if cards.empty:
            say("The test dataset does not contain any cards", RED, WHITE)
            return

        picker = tk.Toplevel(win, bg=BG)
        picker.title("Choose a test student card")
        picker.geometry("520x500")

        tk.Label(
            picker,
            text="Select a student card from the test dataset",
            bg=BG, fg=INK, font=(FONT, 14, "bold")
        ).pack(padx=18, pady=(18, 10))

        listing = tk.Frame(picker, bg=BG)
        listing.pack(fill="both", expand=True, padx=18, pady=8)

        scrollbar = tk.Scrollbar(listing)
        scrollbar.pack(side="right", fill="y")

        card_list = tk.Listbox(
            listing, font=(FONT, 11),
            yscrollcommand=scrollbar.set,
            activestyle="dotbox", selectmode=tk.SINGLE
        )
        card_list.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=card_list.yview)

        for _, row in cards.iterrows():
            code = str(row.get("code", "Unknown code"))
            matches = roster[roster.code.astype(str) == code]
            if not matches.empty:
                student_name = str(matches.iloc[0].get("name_en", ""))
                label = f"{code}  -  {student_name}"
            else:
                label = code
            card_list.insert(tk.END, label)

        card_list.selection_set(0)
        card_list.activate(0)

        def confirm_card():
            selection = card_list.curselection()
            if not selection:
                say("Please select a card first", RED, WHITE)
                return

            row_index = selection[0]
            selected_code = str(cards.iloc[row_index]["code"])
            matches = roster[roster.code.astype(str) == selected_code]

            if matches.empty:
                say(f"Student code {selected_code} is not in the roster", RED, WHITE)
                return

            try:
                demo_frame = card_frame(cards, row_index)
            except Exception as exc:
                say(f"Could not load this card: {exc}", RED, WHITE)
                return

            s.update(
                mode="dataset",
                lecture=ACTIVE["lecture"],
                deadline=time.time() + CARD_TIMEOUT,
                last=None, count=0, pause=0, demo=demo_frame
            )
            mode_frame.pack_forget()
            picker.destroy()
            set_step(1)
            say(f"Processing selected test card: {selected_code}")
            loop()

        button(picker, "Use Selected Card", confirm_card).pack(
            fill="x", padx=18, pady=(8, 18)
        )

    def reset():
        s.update(
            lecture=None, last=None, count=0, pause=0,
            demo=None, deadline=0
        )
        info.config(text="")
        set_step(0)

        if s["mode"] == "dataset":
            s["mode"] = None
            show_modes()
            say("Choose another check-in method")
        else:
            say("Point the camera at the QR on the doctor's screen")

    def finish(message, color):
        say(message, color, WHITE)
        s.update(lecture=None, pause=time.time() + SHOW_SEC)

    def loop():
        if not win.winfo_exists():
            return

        if s["mode"] == "camera":
            cap = s["cap"]
            ok, frame = cap.read() if cap and cap.isOpened() else (False, None)
        elif s["mode"] == "dataset" and s["demo"] is not None:
            ok, frame = True, s["demo"].copy()
        else:
            return

        if not ok:
            win.after(100, loop)
            return

        if s["pause"]:
            if time.time() > s["pause"]:
                reset()
            else:
                cam.photo = to_photo(frame, 640)
                cam.config(image=cam.photo)
                win.after(100, loop)
                return

        elif s["lecture"] is None:
            if s["mode"] == "camera":
                text, _, _ = detector.detectAndDecode(frame)
                if text:
                    lecture, err = check_token(text)
                    if lecture:
                        s.update(
                            lecture=lecture,
                            deadline=time.time() + CARD_TIMEOUT
                        )
                        set_step(1)
                    else:
                        say(err, RED, WHITE)

        else:
            left = int(s["deadline"] - time.time())
            x1, y1, x2, y2 = guide_rect(frame)
            res = recognize_roi(frame[y1:y2, x1:x2], W, codes)

            same = res["accepted"] and res["code"] == s["last"]
            s.update(
                last=res["code"] if res["accepted"] else None,
                count=s["count"] + 1 if same else 1
            )

            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                (234, 34, 6) if res["accepted"] else (255, 255, 255), 3
            )

            if s["mode"] == "dataset":
                say("Recognizing the selected card from the test dataset...")
            else:
                say(f"{s['lecture']}  ·  put the code line inside the box  ·  {left} s")

            if left <= 0:
                finish("Time is up. Please try again.", RED)

            elif s["count"] >= STABLE_FRAMES:
                found = roster[roster.code.astype(str) == str(s["last"])]
                if found.empty:
                    finish("The recognized student is not in the roster", RED)
                else:
                    student = found.iloc[0]
                    info.config(
                        text=f"{student['name']}  ·  {student.name_en}\n{student.code}"
                    )
                    err = record(s["lecture"], student)
                    finish(
                        f"{student.name_en}  ·  {err}" if err
                        else f"✓  {student.name_en} is present",
                        RED if err else GREEN
                    )

        cam.photo = to_photo(frame, 640)
        cam.config(image=cam.photo)
        win.after(30, loop)

    def close_window():
        cap = s.get("cap")
        if cap is not None:
            cap.release()
        win.destroy()

    win.protocol("WM_DELETE_WINDOW", close_window)
    show_modes()
    say("Choose camera scanning or a card from the test dataset")


def main():
    roster = pd.concat([load_roster("data/students.csv"), load_roster("data/test_roster.csv")])
    roster, W = roster.drop_duplicates("code").reset_index(drop=True), load_model("models/ova_W.npz")
    cards = pd.read_excel("data/excel/test.xlsx", dtype={"code": str})
    root = tk.Tk(); root.title("Smart Attendance"); root.configure(bg=WHITE); root.resizable(False, False)
    tk.Frame(root, bg=BLUE, height=8).pack(fill="x")
    body = tk.Frame(root, bg=WHITE, padx=40, pady=26); body.pack()
    logo(body, 190, WHITE).pack()
    tk.Label(body, text="Smart Attendance", bg=WHITE, fg=INK, font=(FONT, 24, "bold")).pack(pady=(10, 0))
    tk.Label(body, text="Student card  +  live lecture QR", bg=WHITE, fg=GREY, font=(FONT, 11)).pack()
    tk.Label(body, text="LECTURE CODE", bg=WHITE, fg=BLUE, font=(FONT, 9, "bold")).pack(anchor="w", pady=(22, 4))
    lecture = tk.Entry(body, font=(FONT, 14), bg=BG, fg=INK, relief="flat", justify="center",
                       highlightthickness=2, highlightbackground=SOFT, highlightcolor=BLUE, insertbackground=BLUE)
    lecture.insert(0, "CS101-L01"); lecture.pack(fill="x", ipady=8)
    start = lambda: doctor_window(root, lecture.get().strip().replace("|", "-") or "Lecture")
    button(body, "Start lecture  →", start).pack(fill="x", pady=(16, 8))
    button(body, "Student check-in", lambda: student_window(root, roster, W, cards),
           fill=SOFT, fg=BLUE, hover="#C7D0FF").pack(fill="x")
    tk.Label(body, text="Faculty of Artificial Intelligence · Kafrelsheikh University",
             bg=WHITE, fg=GREY, font=(FONT, 9)).pack(pady=(22, 0))
    root.mainloop()


if __name__ == "__main__":
    main()
