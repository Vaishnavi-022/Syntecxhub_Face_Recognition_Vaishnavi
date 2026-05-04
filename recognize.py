import cv2
import os
import numpy as np

def load_images(path):
    images = []
    labels = []
    names = {}

    label_id = 0

    for person in os.listdir(path):
        names[label_id] = person
        person_path = os.path.join(path, person)

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path, 0)
            if img is None:
                continue

            images.append(img)
            labels.append(label_id)

        label_id += 1

    return images, labels, names


images, labels, names = load_images("dataset")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(images, np.array(labels))

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]

        label, confidence = recognizer.predict(roi)
        name = names[label] if confidence < 100 else "Unknown"

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, name, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()