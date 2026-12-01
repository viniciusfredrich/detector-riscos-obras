import cv2
import numpy as np
from mss import mss
from pathlib import Path

from detector import Detector, MODEL_NAME, LABELS, COLORS


detector = Detector(Path("models") / MODEL_NAME)
tela = mss()

monitor = tela.monitors[1]
regiao = dict(monitor)

while True:
    imagem = np.array(tela.grab(regiao))
    imagem = cv2.cvtColor(imagem, cv2.COLOR_BGRA2BGR)

    for deteccao in detector.detect(imagem, 0.35):
        x1, y1, x2, y2 = deteccao.box

        cv2.rectangle(imagem, (x1, y1), (x2, y2), COLORS[deteccao.cls], 2,)
        cv2.putText(imagem,f"{LABELS[deteccao.cls]} {deteccao.score:.2f}",(x1, y1), 0, 0.5, COLORS[deteccao.cls], 2,)

    cv2.imshow("Deteccao", cv2.resize(imagem, None, fx=0.7, fy=0.7))

    if cv2.waitKey(1) == ord("q"):
        break

cv2.destroyAllWindows()