import cv2
import mediapipe as mp
import numpy as np
import pickle
import time

mp_face = mp.solutions.face_mesh
SEU_NOME = "Marcos"  # troque pelo seu nome

cap = cv2.VideoCapture(0)

# aquecimento da camera
print("Inicializando camera...")
for i in range(30):
    cap.read()
time.sleep(1)

print("Olhe para a camera e pressione ESPACO para cadastrar seu rosto...")

with mp_face.FaceMesh(max_num_faces=1, min_detection_confidence=0.7) as face_mesh:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = face_mesh.process(rgb)

        if resultado.multi_face_landmarks:
            cv2.putText(frame, "Rosto detectado! Pressione ESPACO", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Nenhum rosto detectado", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Cadastro", frame)

        if cv2.waitKey(1) & 0xFF == ord(' '):
            if resultado.multi_face_landmarks:
                landmarks = resultado.multi_face_landmarks[0]
                pontos = np.array([[lm.x, lm.y, lm.z]
                                   for lm in landmarks.landmark]).flatten()
                dados = {"encodings": [pontos], "nomes": [SEU_NOME]}
                with open("rostos.pkl", "wb") as f:
                    pickle.dump(dados, f)
                print(f"Rosto de {SEU_NOME} cadastrado com sucesso!")
                break
            else:
                print("Nenhum rosto na tela. Tente novamente.")

cap.release()
cv2.destroyAllWindows()