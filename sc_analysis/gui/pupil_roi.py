"""Dialog: drag a box around the eye on a frame of the eye video."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets


class EyeRoiDialog(QtWidgets.QDialog):
    def __init__(self, video, roi=None, parent=None):
        super().__init__(parent)
        import cv2
        self.setWindowTitle('Eye region')
        self.resize(820, 680)
        self._path = video
        self.cap = cv2.VideoCapture(video)
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        self.roi = None
        lay = QtWidgets.QVBoxLayout(self)
        tip = QtWidgets.QLabel('Drag / resize the box so it surrounds the whole eye with a little margin '
                               '(the pupil must stay inside when the face moves). Use the slider to check '
                               'frames across the video.')
        tip.setWordWrap(True)
        lay.addWidget(tip)
        self.view = pg.GraphicsLayoutWidget()
        self.vb = self.view.addViewBox(lockAspect=True, invertY=True)
        self.img = pg.ImageItem(axisOrder='row-major')
        self.vb.addItem(self.img)
        lay.addWidget(self.view, 1)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, self.n - 1)
        self.slider.valueChanged.connect(self._show)
        lay.addWidget(self.slider)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        auto = bb.addButton('Automatic', QtWidgets.QDialogButtonBox.ResetRole)
        auto.clicked.connect(self._auto)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        fr = self._frame(0)
        h, w = fr.shape
        x0, x1, y0, y1 = roi if roi else (w * 0.3, w * 0.7, h * 0.3, h * 0.7)
        self.box = pg.RectROI([x0, y0], [x1 - x0, y1 - y0], pen=pg.mkPen('#ff5a36', width=2),
                              maxBounds=QtCore.QRectF(0, 0, w, h))
        self.box.addScaleHandle([0, 0], [1, 1])
        self.vb.addItem(self.box)
        self._show(0)

    def _frame(self, i):
        import cv2
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = self.cap.read()
        if not ok:
            return np.zeros((480, 640), np.uint8)
        return cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)

    def _show(self, i):
        self.img.setImage(self._frame(i), levels=(0, 255))

    def _auto(self):
        from ..core.pupil_detect import find_eye_roi
        x0, x1, y0, y1 = find_eye_roi(self._path)
        self.box.setPos([x0, y0]); self.box.setSize([x1 - x0, y1 - y0])

    def _ok(self):
        p, s = self.box.pos(), self.box.size()
        self.roi = [int(round(p.x())), int(round(p.x() + s.x())), int(round(p.y())), int(round(p.y() + s.y()))]
        self.accept()

    def done(self, r):
        try:
            self.cap.release()
        except Exception:
            pass
        super().done(r)
