import cv2
import mediapipe as mp
import pyautogui
import subprocess
import time

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

ultimo_gesto = ""
ultimo_tempo = 0
DELAY = 2  # segundos entre ações para não repetir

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

def executar_acao(gesto):
    global ultimo_gesto, ultimo_tempo
    agora = time.time()

    if gesto == ultimo_gesto and agora - ultimo_tempo < DELAY:
        return  # evita repetir a mesma ação

    ultimo_gesto = gesto
    ultimo_tempo = agora

    if gesto == "PUNHO":
        pyautogui.hotkey('command', 'm')  # minimizar

    elif gesto == "1 DEDO":
        subprocess.Popen(['open', '-a', 'Safari'])  # abrir navegador

    elif gesto == "2 DEDOS":
        pyautogui.hotkey('command', 'w')  # fechar aba

    elif gesto == "3 DEDOS":
        pyautogui.hotkey('command', 'shift', '3')  # screenshot

    elif gesto == "MAO ABERTA":
        pyautogui.hotkey('command', 'ctrl', 'f')  # maximizar/tela cheia

def identificar_gesto(dedos):
    if dedos == [0, 0, 0, 0]:
        return "PUNHO"
    elif dedos == [1, 0, 0, 0]:
        return "1 DEDO"
    elif dedos == [1, 1, 0, 0]:
        return "2 DEDOS"
    elif dedos == [1, 1, 1, 0]:
        return "3 DEDOS"
    elif dedos == [1, 1, 1, 1]:
        return "MAO ABERTA"
    else:
        return ""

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

                if gesto:
                    executar_acao(gesto)
                    h, w, _ = frame.shape
                    cv2.putText(frame, gesto, (w//4, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)

        cv2.imshow("Controle por Gestos", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()