from xml.etree.ElementTree import tostring

from ultralytics import YOLO
import numpy as np
import time
import torch
import cv2
import mss
import pyautogui
import pydirectinput
import threading

from win32api import Sleep

screen_w, screen_h = pyautogui.size()
center_x, center_y = screen_w // 2, screen_h // 2
CAP_WIDTH, CAP_HEIGHT = 1000, 1000
monitor = {
    "top": max(0, center_y - CAP_HEIGHT // 2),
    "left": max(0, center_x - CAP_WIDTH // 2),
    "width": CAP_WIDTH,
    "height": CAP_HEIGHT
}

yolo_model_path = r"best.pt"	#originally used the .engine version of neuro model (YOLOv8s)
CONF = 0.8
IMGSZ = 640

TARGET_BALL = 0
TARGET_WALL = 1

previous_key = None
centers = {'wall_center': None, 'ball_center': None}
levels = {'wall_level': None, 'ball_level': None}

def walling():
    global previous_key

    while True:
        TOLERANCE = 60

        time.sleep(0.01)    #need cuz thread is using shared data

        if centers['wall_center'] is None or centers['ball_center'] is None:
            if previous_key:
                pydirectinput.keyUp(previous_key)
                previous_key = None
            continue

        # print("levels -  ball:")
        # print(levels["ball_level"])
        # print(" wall:")
        # print(levels["wall_level"])
        # print('')

        if levels["wall_level"] - levels["ball_level"] < 80:	#somehow it counts wall is higher than the ball, it's vice versa
            TOLERANCE=30


        diff = centers['wall_center'] - centers['ball_center']


        # move left
        if diff > TOLERANCE:
            key = 'left'
        # move right
        elif diff < -TOLERANCE:
            key = 'right'
        else:
            key = None  # almost in cetner, don't move

        # if direction has changed, change the key
        if key != previous_key:
            if previous_key:
                pydirectinput.keyUp(previous_key)
            if key:
                pydirectinput.keyDown(key)

            previous_key = key

def main():
    model = YOLO(yolo_model_path)
    sct = mss.mss()

    waller = threading.Thread(target=walling, args=(), daemon=True)
    waller.start()

    while True:
        sct_img = sct.grab(monitor)
        frame = cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2BGR)

        results = model.predict(frame, conf = CONF, device = "cuda", verbose = False)[0]

        for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
            x1,y1,x2,y2 = box
            if cls == 1:
                centers['wall_center'] = (x1 + x2)/2
                levels["wall_level"] = (y1+y2)/2
            elif cls == 0:
                centers['ball_center'] = (x1+x2)/2
                levels["ball_level"] = (y1 + y2) / 2

main()