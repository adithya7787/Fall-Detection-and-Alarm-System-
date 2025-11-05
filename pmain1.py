"""
import cv2
from ultralytics import YOLO
import pandas as pd
import cvzone
model = YOLO("yolov10s.pt")  
 
def RGB(event, x, y, flags, param):
    if event == cv2.EVENT_MOUSEMOVE:
        point = [x, y]
        print(point)
cv2.namedWindow('RGB')
cv2.setMouseCallback('RGB', RGB)
cap=cv2.VideoCapture('fall5.mp4')
my_file = open("coco.txt", "r")
data = my_file.read()
class_list = data.split("\n")


count=0
while True:
    ret,frame = cap.read()
    count += 1
    if count % 3 != 0:
        continue
    if not ret:
       break
    frame = cv2.resize(frame, (1020, 600))

    results = model(frame)
    a = results[0].boxes.data
    px = pd.DataFrame(a).astype("float")
    list=[]
    for index, row in px.iterrows():
        x1 = int(row[0])
        y1 = int(row[1])
        x2 = int(row[2])
        y2 = int(row[3])
        
        d = int(row[5])
        c = class_list[d]
        cvzone.putTextRect(frame,f'{c}',(x1,y1),1,1)
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)    


#        h=y2-y1
#        w=x2-x1
#        thresh=h-w
#        print(thresh) 
#        if 'person' in c:
#            if thresh <0:

#                cvzone.putTextRect(frame,f'{"person_fall"}',(x1,y1),1,1)
#                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)
#            else:
#                cvzone.putTextRect(frame,f'{c}',(x1,y1),1,1)
#                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)    

    cv2.imshow("RGB", frame)
    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()


"""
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

# Telegram Credentials
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Twilio Credentials
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")
DESTINATION_PHONE_NUMBER = os.getenv("DESTINATION_PHONE_NUMBER")

# Alarm
ALARM_SOUND = os.getenv("ALARM_SOUND")

# Initialize Twilio Client
twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

# Load YOLOv10 model
model = YOLO("yolov10s.pt")

# Load class labels
with open("coco.txt", "r") as my_file:
    class_list = my_file.read().split("\n")

# Initialize pygame for alarm
pygame.mixer.init()
alarm = pygame.mixer.Sound(ALARM_SOUND)

# Send Telegram alert
def send_telegram_alert(image_path):
    message = "🚨 Fall detected! Immediate attention required!"
    requests.post(
        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
        data={"chat_id": TELEGRAM_CHAT_ID, "text": message}
    )
    with open(image_path, "rb") as image:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
            data={"chat_id": TELEGRAM_CHAT_ID},
            files={"photo": image}
        )

# Send SMS alert
def send_sms_alert():
    twilio_client.messages.create(
        body="🚨 Fall detected! Immediate attention required!",
        from_=TWILIO_PHONE_NUMBER,
        to=DESTINATION_PHONE_NUMBER
    )

# Capture video
cap = cv2.VideoCapture('fallBed.mp4')

# Variables
fall_detected_time = 0
alarm_cooldown = 5
fall_frame_count = {}
fall_threshold = 5
fall_image_path = "fall_detected.jpg"
frame_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_counter += 1
    if frame_counter % 2 != 0:
        continue

    frame = cv2.resize(frame, (1020, 600))
    results = model(frame)
    detections = results[0].boxes.data
    px = pd.DataFrame(detections).astype("float")

    for _, row in px.iterrows():
        x1, y1, x2, y2, _, class_id = map(int, row[:6])
        class_name = class_list[class_id]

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
                        cv2.imwrite(fall_image_path, frame)
                        send_telegram_alert(fall_image_path)
                        send_sms_alert()
            else:
                fall_frame_count[person_id] = 0
                cvzone.putTextRect(frame, class_name, (x1, y1 - 10), 1, 1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Hospital Bed Fall Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
