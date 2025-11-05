import cv2
from ultralytics import YOLO
import pandas as pd
import cvzone
import pygame
import time
import requests
import os
from twilio.rest import Client
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Telegram
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Twilio
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")
DESTINATION_PHONE_NUMBER = os.getenv("DESTINATION_PHONE_NUMBER")

# Files and model
ALARM_SOUND = os.getenv("ALARM_SOUND")
FALL_IMAGE_PATH = os.getenv("FALL_IMAGE_PATH")
VIDEO_SOURCE = os.getenv("VIDEO_SOURCE")
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH")
COCO_CLASSES = os.getenv("COCO_CLASSES")

# Initialize clients
twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
pygame.mixer.init()
alarm = pygame.mixer.Sound(ALARM_SOUND)

# Load model
model = YOLO(YOLO_MODEL_PATH)

# Load class labels
with open(COCO_CLASSES, "r") as my_file:
    class_list = my_file.read().split("\n")

# Send Telegram Alert
def send_telegram_alert(image_path):
    message = "🚨 Fall Detected! Immediate attention required!"
    msg_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    requests.post(msg_url, data={"chat_id": TELEGRAM_CHAT_ID, "text": message})
    img_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    with open(image_path, "rb") as img:
        requests.post(img_url, data={"chat_id": TELEGRAM_CHAT_ID}, files={"photo": img})

# Send SMS Alert
def send_sms_alert():
    twilio_client.messages.create(
        body="🚨 Fall detected! Immediate attention required!",
        from_=TWILIO_PHONE_NUMBER,
        to=DESTINATION_PHONE_NUMBER
    )

# Video
cap = cv2.VideoCapture(VIDEO_SOURCE)

# Variables
fall_detected_time = 0
alarm_cooldown = 5
fall_frame_count = {}
fall_threshold = 5
frame_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_counter += 1
    if frame_counter % 2 != 0:
        continue

    frame = cv2.resize(frame, (1020, 600))
    results = model(frame, conf=0.3)
    detections = results[0].boxes.data
    px = pd.DataFrame(detections).astype("float")

    for _, row in px.iterrows():
        x1, y1, x2, y2, score, class_id = map(int, row[:6])
        class_name = class_list[class_id]

        print("Detected:", class_name)
        cvzone.putTextRect(frame, class_name, (x1, y1 - 10), 1, 1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

        if class_name == 'person':
            height = y2 - y1
            width = x2 - x1
            aspect_ratio = height / width
            center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
            person_id = f"{center_x}-{center_y}"

            if aspect_ratio < 0.8:
                fall_frame_count[person_id] = fall_frame_count.get(person_id, 0) + 1
                if fall_frame_count[person_id] >= fall_threshold:
                    cvzone.putTextRect(frame, "FALL DETECTED!", (x1, y1 - 10), 1, 1, colorR=(0, 0, 255))
                    cv2.circle(frame, (center_x, center_y), int(max(width, height) * 0.6), (0, 0, 255), 5)
                    if time.time() - fall_detected_time > alarm_cooldown:
                        alarm.play()
                        fall_detected_time = time.time()
                        cv2.imwrite(FALL_IMAGE_PATH, frame)
                        send_telegram_alert(FALL_IMAGE_PATH)
                        send_sms_alert()
            else:
                fall_frame_count[person_id] = 0

    cv2.imshow("Fall Detection + Object Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
