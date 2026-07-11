import cv2
import mediapipe as mp
import pyttsx3
import time

# 🔊 Voice engine
engine = pyttsx3.init()
engine.setProperty('rate', 130)

# 🤚 Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

sentence = []
last_added_time = 0
delay = 1.5

gesture_map = {
    0: "Hello",
    1: "I",
    2: "Love",
    3: "You",
    4: "Good",
    5: "Thanks"
}

def count_fingers(hand_landmarks):
    fingers = []
    tips = [4, 8, 12, 16, 20]

    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    for tip in tips[1:]:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)

# 🎥 Camera
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            total_fingers = count_fingers(handLms)

            if total_fingers in gesture_map:
                current_time = time.time()

                if current_time - last_added_time > delay:
                    word = gesture_map[total_fingers]
                    sentence.append(word)
                    last_added_time = current_time

                cv2.putText(img, f'Gesture: {gesture_map[total_fingers]}',
                            (10, 150),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (255, 255, 0), 2)

    sentence_text = " ".join(sentence)

    # 🖥 UI
    cv2.rectangle(img, (0, 0), (640, 120), (0, 0, 0), -1)

    cv2.putText(img, "Sentence:", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2)

    cv2.putText(img, sentence_text, (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

    cv2.putText(img, "SPACE: Speak | C: Clear | ESC: Exit",
                (10, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (200, 200, 200), 2)

    cv2.imshow("Gesture to Speech", img)

    key = cv2.waitKey(1)

    # 🔊 PRESS SPACE TO SPEAK
    if key == 32:  # space bar
        if sentence_text != "":
            engine.say(sentence_text)
            engine.runAndWait()

    # Clear
    if key == ord('c'):
        sentence = []

    # Exit
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()