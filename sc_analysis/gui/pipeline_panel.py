"""Pipeline dock: run-once setup steps with done/missing status."""
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import pipeline
from ..core.session import STEPS

HELP = {
    'boundaries': 'SpikeGLX: fileTimeSecs of each segment .ap.meta; VisRig/Open Ephys: runs in recording.json -> segment_boundaries.json',
    'ttl': 'SpikeGLX: TTL edges from every OBX file; VisRig: match each run\'s _ttl.csv to the Open Ephys TTL edges (clock fit)',
    'b1': 'SpikeGLX: pair B1 photodiode edges with the Baden protocol; VisRig: label from the Baden run\'s events (photodiode-corrected)',
    'stimuli': 'Parse PsychoPy CSVs or VisRig event logs into condition onsets (P1, gratings) + RFM frame times',
    'pd': 'Photodiode-correct the onsets of every segment (P1, gratings, RFM frames, battery...) - SpikeGLX: '
          'peak-to-trough on the OBX photodiode; VisRig: patch step in aux.bin. Applied when onsets are loaded.',
    'sta': 'Spike-triggered averages for each usable RFM segment (+ combined)',
    'rffit': '2-D Gaussian fits of every STA',
    'rfmode': 'Apply RF mode / SNR / diameter / shift criteria -> rf_results_clean.npy',
}


class PipelinePanel(QtWidgets.QWidget):
    step_done = QtCore.Signal(str)

    def __init__(self, sess_getter, runner, parent=None):
        super().__init__(parent)
        self.sess_getter = sess_getter
        self.runner = runner
        self.rows = {}
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        grid = QtWidgets.QGridLayout()
        grid.setVerticalSpacing(4)
        grid.setHorizontalSpacing(6)
        for i, (key, label, _) in enumerate(STEPS):
            st = QtWidgets.QLabel('●')
            st.setFixedWidth(18)
            st.setAlignment(QtCore.Qt.AlignCenter)
            lb = QtWidgets.QLabel(label)
            lb.setToolTip(HELP.get(key, ''))
            b = QtWidgets.QPushButton('Run')
            b.setFixedWidth(52)
            b.setToolTip(HELP.get(key, ''))
            b.clicked.connect(lambda _=False, k=key: self.run(k))
            grid.addWidget(st, i, 0); grid.addWidget(lb, i, 1); grid.addWidget(b, i, 2)
            self.rows[key] = (st, lb, b)
        lay.addLayout(grid)
        self.overwrite = QtWidgets.QCheckBox('Overwrite existing STA / RF files')
        lay.addWidget(self.overwrite)
        h = QtWidgets.QHBoxLayout()
        self.all_btn = QtWidgets.QPushButton('Run all missing')
        self.all_btn.setObjectName('primary')
        self.all_btn.clicked.connect(self.run_all)
        self.cancel_btn = QtWidgets.QPushButton('Cancel')
        self.cancel_btn.clicked.connect(self._cancel)
        h.addWidget(self.all_btn); h.addWidget(self.cancel_btn)
        lay.addLayout(h)
        lay.addStretch(1)
        self._queue = []

    def refresh(self):
        sess = self.sess_getter()
        for key, (st, lb, b) in self.rows.items():
            done = sess.step_done(key)
            if key == 'b1' and sess.cfg.b1_segment not in (sess.order if sess.step_done('boundaries') else []):
                st.setText('–'); st.setStyleSheet('color:#b3b9c6'); st.setToolTip('no B1 segment')
                continue
            st.setText('●')
            st.setStyleSheet('color: #2e9d55; font-size: 13pt' if done else 'color: #c9ced8; font-size: 13pt')
            st.setToolTip('done' if done else 'not run yet')

    def run(self, key, then=None):
        sess = self.sess_getter()
        label = [l for k, l, _ in STEPS if k == key][0]

        def done(_):
            self.refresh()
            self.step_done.emit(key)
            if then:
                then()
        self.runner.run(label.split('  ', 1)[-1], pipeline.run_step, sess, key,
                        overwrite=self.overwrite.isChecked(), on_done=done,
                        on_fail=lambda m: (self.refresh(), self._queue.clear(), self._fail(label, m)),
                        cancel=key in ('sta', 'rffit'))

    def _fail(self, label, msg):
        QtWidgets.QMessageBox.warning(self, label, msg)

    def run_all(self):
        sess = self.sess_getter()
        self._queue = []
        for key, _, _ in STEPS:
            if key == 'b1':
                try:
                    if sess.cfg.b1_segment not in sess.order:
                        continue
                except Exception:
                    pass
            if not sess.step_done(key) or (key in ('sta', 'rffit') and self.overwrite.isChecked()):
                self._queue.append(key)
        self._next()

    def _next(self):
        if not self._queue:
            return
        k = self._queue.pop(0)
        self.run(k, then=self._next)

    def _cancel(self):
        self._queue = []
        self.runner.cancel()
