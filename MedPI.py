import cv2
import mediapipe as mp
import numpy as np
import math
import pygame
import time

# =============================
# 🔊 SETUP AUDIO (pygame)
# =============================
pygame.mixer.init()
audio_file = "sunflower-street-drumloop-85bpm-163900.mp3"
pygame.mixer.music.load(audio_file)
pygame.mixer.music.play(-1)  # Loop indefinitely

# Initial volume
pygame.mixer.music.set_volume(0.5)  # Range: 0.0 to 1.0

# =============================
# ✋ SETUP MEDIAPIPE + CAMERA
# =============================
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1)
mpDraw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)
pTime = 0

while True:
    success, img = cap.read()
    if not success:
        break

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lmList = []
            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append((id, cx, cy))

            if lmList:
                # Thumb tip (id 4) and index tip (id 8)
                x1, y1 = lmList[4][1], lmList[4][2]
                x2, y2 = lmList[8][1], lmList[8][2]

                # Draw landmarks
                cv2.circle(img, (x1, y1), 10, (255, 0, 0), -1)
                cv2.circle(img, (x2, y2), 10, (255, 0, 0), -1)
                cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)

                # Distance and volume mapping
                length = math.hypot(x2 - x1, y2 - y1)
                vol = np.interp(length, [20, 200], [0, 1])  # Map to 0–1
                vol_bar = np.interp(length, [20, 200], [400, 150])
                vol_per = np.interp(length, [20, 200], [0, 100])

                # Set music volume
                pygame.mixer.music.set_volume(vol)


                # Draw volume bar and percentage
                cv2.putText(img, f'Vol: {int(vol_per)}%', (40, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                cv2.rectangle(img, (50, 150), (85, 400), (255, 0, 0), 2)
                cv2.rectangle(img, (50, int(vol_bar)), (85, 400), (255, 0, 0), -1)

    # FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Hand Gesture Volume Control", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()
