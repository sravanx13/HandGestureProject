import cv2
import mediapipe as mp
import os
import csv

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

dataset_path = "dataset"
output_file = "data.csv"

data = []

for label in os.listdir(dataset_path):
    label_path = os.path.join(dataset_path, label)

    for img_name in os.listdir(label_path):
        img_path = os.path.join(label_path, img_name)

        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:

                row = []

                for lm in handLms.landmark:
                    row.append(lm.x)
                    row.append(lm.y)

                row.append(label)
                data.append(row)

# Save to CSV
with open(output_file, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerows(data)

print("✅ Data saved to data.csv")