import cv2
import sys

url = "rtsp://admin:Cliente123@192.168.1.100:554/cam/realmonitor?channel=18&subtype=0"

print(f"Testando: {url}")
print("Conectando...")

cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("ERRO: nao foi possivel abrir o stream.")
    sys.exit(1)

ret, frame = cap.read()
cap.release()

if not ret or frame is None:
    print("ERRO: stream aberto mas nao retornou frame.")
    sys.exit(1)

print(f"OK! Frame capturado: {frame.shape[1]}x{frame.shape[0]} pixels")
cv2.imwrite("teste_frame.jpg", frame)
print("Frame salvo em teste_frame.jpg")
