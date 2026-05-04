import cv2
import os

name = input("Enter person's name: ")

path = f"dataset/{name}"
os.makedirs(path, exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
count = 0

print("Capturing images... Press 'q' to stop")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Capture", frame)

    cv2.imwrite(f"{path}/{count}.jpg", frame)
    count += 1

    if cv2.waitKey(1) & 0xFF == ord('q') or count == 50:
        break

cap.release()
cv2.destroyAllWindows()

print("Images captured successfully!")