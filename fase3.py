import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def dedos_levantados(landmarks):
    dedos = []
    pontas = [8, 12, 16, 20]
    juntas = [6, 10, 14, 18]

    for ponta, junta in zip(pontas, juntas):
        if landmarks[ponta].y < landmarks[junta].y:
            dedos.append(1)
        else:
            dedos.append(0)

    return dedos

def identificar_gesto(dedos):
    total = sum(dedos)

    if dedos == [0, 0, 0, 0]:
        return "PUNHO - Minimizar"
    elif dedos == [1, 0, 0, 0]:
        return "1 DEDO - Abrir navegador"
    elif dedos == [1, 1, 0, 0]:
        return "2 DEDOS - Fechar janela"
    elif dedos == [1, 1, 1, 0]:
        return "3 DEDOS - Screenshot"
    elif dedos == [1, 1, 1, 1]:
        return "Maximizar"
    elif dedos == [0, 1, 0, 0]:
        return "VAI TOMAR NO CU FLAMENGO"
    else:
        return f"Gesto desconhecido ({total} dedos)"

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        resultado = hands.process(rgb)
        rgb.flags.writeable = True

        if resultado.multi_hand_landmarks:
            for hand_landmarks in resultado.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                landmarks = hand_landmarks.landmark
                dedos = dedos_levantados(landmarks)
                gesto = identificar_gesto(dedos)

                h, w, _ = frame.shape
                cv2.putText(frame, gesto, (w//4, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)

        cv2.imshow("Gestos", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()