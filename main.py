import cv2
import mediapipe as mp
import pyttsx3
import time

# ==========================
# MediaPipe Hands
# ==========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# ==========================
# Variables
# ==========================
sentence = []
last_added_time = 0
delay = 1.5

# ==========================
# Gesture Mapping
# ==========================
gesture_map = {
    0: "Hello",
    1: "How are you",
    2: "I am fine",
    3: "Thank You",
    4: "Please",
    5: "Good Bye"
}

# ==========================
# Finger Counting Function
# ==========================
def count_fingers(hand_landmarks):

    fingers = []
    tips = [4, 8, 12, 16, 20]

    # Thumb
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for tip in tips[1:]:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)

# ==========================
# Camera
# ==========================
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

            mp_draw.draw_landmarks(
                img,
                handLms,
                mp_hands.HAND_CONNECTIONS
            )

            total_fingers = count_fingers(handLms)

            if total_fingers in gesture_map:

                current_time = time.time()

                if current_time - last_added_time > delay:

                    word = gesture_map[total_fingers]

                    sentence.append(word)

                    last_added_time = current_time

                cv2.putText(
                    img,
                    "Gesture : " + gesture_map[total_fingers],
                    (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2
                )

    sentence_text = " ".join(sentence)

    # ==========================
    # UI
    # ==========================
    cv2.rectangle(img, (0, 0), (640, 120), (0, 0, 0), -1)

    cv2.putText(
        img,
        "Sentence:",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        img,
        sentence_text,
        (10, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        img,
        "SPACE = Speak | C = Clear | ESC = Exit",
        (10, 450),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("AI Hand Gesture to Speech", img)

    key = cv2.waitKey(1) & 0xFF

    # SPACE -> Speak
    if key == 32:

        if sentence_text.strip() != "":

            # Create a NEW engine every time
            engine = pyttsx3.init()

            engine.setProperty('rate', 130)

            engine.say(sentence_text)

            engine.runAndWait()

            engine.stop()

    # C -> Clear
    elif key == ord('c'):

        sentence.clear()

        last_added_time = 0

    # ESC -> Exit
    elif key == 27:

        break

cap.release()

cv2.destroyAllWindows()