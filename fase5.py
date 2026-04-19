import cv2
import mediapipe as mp
import numpy as np
import pickle
import time

mp_face = mp.solutions.face_mesh

with open("rostos.pkl", "rb") as f:
    dados = pickle.load(f)

encodings_salvos = dados["encodings"]
nomes_salvos = dados["nomes"]

cap = cv2.VideoCapture(0)

print("Inicializando camera...")
for i in range(30):
    cap.read()
time.sleep(1)

print("Identificando rostos...")

def identificar_rosto(pontos_atual):
    melhor_nome = "Desconhecido"
    melhor_distancia = 0.3
    for i, encoding in enumerate(encodings_salvos):
        distancia = np.linalg.norm(pontos_atual - encoding)
        if distancia < melhor_distancia:
            melhor_distancia = distancia
            melhor_nome = nomes_salvos[i]
    return melhor_nome

with mp_face.FaceMesh(max_num_faces=1, min_detection_confidence=0.7) as face_mesh:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = face_mesh.process(rgb)

        if resultado.multi_face_landmarks:
            landmarks = resultado.multi_face_landmarks[0]
            pontos = np.array([[lm.x, lm.y, lm.z]
                               for lm in landmarks.landmark]).flatten()
            nome = identificar_rosto(pontos)
            h, w, _ = frame.shape
            cv2.putText(frame, nome, (w//4, h//2),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)

        cv2.imshow("Identificacao", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()