import cv2
import os

name = input("Enter name: ")
path = f"dataset/{name}"
os.makedirs(path, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Capture", frame)

    cv2.imwrite(f"{path}/{count}.jpg", frame)
    count += 1

    if cv2.waitKey(1) & 0xFF == ord('q') or count == 20:
        break

cap.release()
cv2.destroyAllWindows()
print("Images saved!")