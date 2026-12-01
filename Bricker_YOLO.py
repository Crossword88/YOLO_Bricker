from ultralytics import YOLO
import numpy as np
import cv2
import mss
import pyautogui
import pydirectinput
import threading
import math
import time

screen_w, screen_h = pyautogui.size()
center_x, center_y = screen_w // 2, screen_h // 2
CAP_WIDTH, CAP_HEIGHT = 1000, 1000
monitor = {
    "top": max(0, center_y - CAP_HEIGHT // 2),
    "left": max(0, center_x - CAP_WIDTH // 2),
    "width": CAP_WIDTH,
    "height": CAP_HEIGHT
}

pydirectinput.PAUSE = 0

yolo_model_path = r"best.pt"	#originally used the .engine version of neuro model (YOLOv25s)
CONF = 0.8
IMGSZ = 640

TARGET_BALL = 0
TARGET_WALL = 1

dy = 0
dx = 0

previous_key = None

ball = {'x': 0, 'y': 0}
platform = 0

def is_valid_number(val):
    return val is not None and math.isfinite(float(val))

def walling():
    global previous_key
    key = 0

    i = 0
    while True:
        try:
            bx = float(ball['x']);
            by = float(ball['y'])
            px = float(platform)
            ldx = float(dx);
            ldy = float(dy)
        except (TypeError, ValueError):
            time.sleep(0.005)
            continue

        if not all(map(math.isfinite, (bx, by, px, ldx, ldy))):
            time.sleep(0.005)
            continue

        if 840 < by:
            print("LOSST")
            pydirectinput.keyUp('right')
            pydirectinput.keyUp('left')
            time.sleep(0.05)
            continue

        diff_y = 840 - by

        if int(ldy) > 0 and diff_y > 0:  # ball is falling
            frames = diff_y / ldy
            point = int(bx + ldx * frames)

            print(f"frame {i}, ball_x {int(bx)}, dir {int(ldx)}, speed {int(ldy)}, "
                  f"dist {int(diff_y)}, frames {int(frames)}, point {point}, platform {int(px)}")

            key = None
            while abs(point - int(px)) >= 15:
                try:
                    bx = float(ball['x']);
                    by = float(ball['y'])
                    px = float(platform)
                    ldx = float(dx);
                    ldy = float(dy)
                except (TypeError, ValueError):
                    break
                if not all(map(math.isfinite, (bx, by, px, ldx, ldy))):
                    break
                diff_y = 840 - by
                if ldy <= 1e-6 or diff_y <= 0:
                    break

                frames = diff_y / ldy
                point = int(bx + ldx * frames)

                if point > int(px):
                    new_key = 'right'
                elif int(px) > point:
                    new_key = 'left'
                else:
                    new_key = None

                if new_key != key:
                    if key:
                        pydirectinput.keyUp(key)
                    if new_key:
                        pydirectinput.keyDown(new_key)
                    key = new_key


            if key:
                pydirectinput.keyUp(key)
            pydirectinput.keyUp('right')
            pydirectinput.keyUp('left')
            i += 1
        else:
            pydirectinput.keyUp('right')
            pydirectinput.keyUp('left')



def main():
    global dx, dy, platform, ball
    model = YOLO(yolo_model_path)
    sct = mss.mss()

    waller = threading.Thread(target=walling, args=(), daemon=True)
    waller.start()

    tmp_y = 0
    tmp_x = 0

    while True:
        sct_img = sct.grab(monitor)
        frame = cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2BGR)

        results = model.predict(frame, conf = CONF, device = "cuda", verbose = False)[0]

        for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
            x1,y1,x2,y2 = box
            if cls == TARGET_WALL:
                platform = (x1 + x2) / 2
            elif cls == TARGET_BALL:
                ball['x'] = (x1 + x2) / 2
                ball['y'] = (y1 + y2) / 2

            dy = ball['y'] - tmp_y
            dx = ball['x'] - tmp_x

        tmp_y = ball['y']
        tmp_x = ball['x']

if __name__ == "__main__":
    main()