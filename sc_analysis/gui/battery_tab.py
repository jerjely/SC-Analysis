"""Battery tab: LiveRF recorded battery (PREF<n>) alignment, per-unit and population views."""
import os

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import battery as B
from ..plots import battery_plots
from .common import Param as P, log, show_error


class DataFrameModel(QtCore.QAbstractTableModel):
    def __init__(self, df=None, parent=None):
        super().__init__(parent)
        self.df = df

    def set(self, df):
        self.beginResetModel(); self.df = df; self.endResetModel()

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if self.df is None else len(self.df)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if self.df is None else self.df.shape[1]

    def data(self, idx, role=QtCore.Qt.DisplayRole):
        if self.df is None or not idx.isValid():
            return None
        v = self.df.iat[idx.row(), idx.column()]
        col = self.df.columns[idx.column()]
        if role == QtCore.Qt.DisplayRole:
            if isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    return ''
                return '{:.3f}'.format(v) if col.endswith('_p') else '{:.2f}'.format(v)
            return str(v)
        if role == QtCore.Qt.UserRole:          # for sorting
            return v
        if role == QtCore.Qt.BackgroundRole and col.endswith('_p') and isinstance(v, (float, np.floating)):
            if np.isfinite(v) and v < self._alpha:
                return QtGui.QBrush(QtGui.QColor('#d8f0d8'))
        if role == QtCore.Qt.TextAlignmentRole and not isinstance(v, str):
            return int(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        return None

    _alpha = 0.05

    def headerData(self, i, orient, role=QtCore.Qt.DisplayRole):
        if role != QtCore.Qt.DisplayRole or self.df is None:
            return None
        return str(self.df.columns[i]) if orient == QtCore.Qt.Horizontal else str(i + 1)


class PopulationTable(QtWidgets.QWidget):
    """One row per unit: target, per-label responses, pair indices, significance."""
    unit_activated = QtCore.Signal(int)

    def __init__(self, tab, parent=None):
        super().__init__(parent)
        self.tab = tab
        self.title = 'Population table'
        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.target = QtWidgets.QComboBox()
        self.resp_only = QtWidgets.QCheckBox('Responsive only')
        self.cols = QtWidgets.QComboBox()
        self.cols.addItems(['responses + indices', 'all columns'])
        b = QtWidgets.QPushButton('Refresh')
        b.clicked.connect(self.redraw)
        s = QtWidgets.QPushButton('Save CSV…')
        s.clicked.connect(self.save_csv)
        for w in (QtWidgets.QLabel('Target'), self.target, self.resp_only, QtWidgets.QLabel('Show'), self.cols):
            row.addWidget(w)
        row.addStretch(1); row.addWidget(b); row.addWidget(s)
        lay.addLayout(row)
        self.view = QtWidgets.QTableView()
        self.model = DataFrameModel()
        self.proxy = QtCore.QSortFilterProxyModel()
        self.proxy.setSourceModel(self.model)
        self.proxy.setSortRole(QtCore.Qt.UserRole)
        self.view.setModel(self.proxy)
        self.view.setSortingEnabled(True)
        self.view.setAlternatingRowColors(True)
        self.view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.view.doubleClicked.connect(self._dbl)
        lay.addWidget(self.view, 1)
        self.text = QtWidgets.QLabel('')
        self.text.setWordWrap(True)
        lay.addWidget(self.text)
        for w in (self.target.currentIndexChanged, self.resp_only.toggled, self.cols.currentIndexChanged):
            w.connect(self.redraw)
        self.df = None

    def refresh_choices(self):
        pass

    def redraw(self):
        sess, seg = self.tab.sg(), self.tab.seg()
        try:
            bat = B.load(sess, seg)
            df = B.unit_table(sess, bat)
        except Exception as e:
            self.model.set(None); self.text.setText(str(e)); self.df = None
            return
        self.df = df
        cur = self.target.currentText()
        self.target.blockSignals(True)
        self.target.clear(); self.target.addItems(['all'] + bat.target_ids + ['no target'])
        if cur:
            self.target.setCurrentText(cur)
        self.target.blockSignals(False)
        d = df
        t = self.target.currentText()
        if t and t != 'all':
            d = d[d['target'] == t]
        if self.resp_only.isChecked():
            d = d[d['responsive']]
        if self.cols.currentIndex() == 0:
            keep = ['unit', 'depth', 'target', 'assigned_by'] + \
                   [c for c in d.columns if c.endswith('_resp') or c.endswith('_index') or
                    (c.startswith('pref_') and c.endswith('_p'))] + ['sig_labels']
            d = d[[c for c in keep if c in d.columns]]
        self.model._alpha = float(sess.cfg.get('battery_alpha', 0.05))
        self.model.set(d.reset_index(drop=True))
        self.view.resizeColumnsToContents()
        n_t = (df['target'] != 'no target').sum()
        self.text.setText('{} units | {} with a target | {} responsive. Green = p < {}. Double-click a row '
                          'to open the unit.'.format(len(df), n_t, int(df['responsive'].sum()), self.model._alpha))

    def _dbl(self, idx):
        src = self.proxy.mapToSource(idx)
        d = self.model.df
        if d is not None:
            self.unit_activated.emit(int(d['unit'].iloc[src.row()]))

    def save_csv(self):
        if self.df is None:
            return
        sess, seg = self.tab.sg(), self.tab.seg()
        name = os.path.join(sess.cfg.save_dir or '', 'battery_{}_units.csv'.format(seg))
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save table', name, 'CSV (*.csv)')
        if p:
            self.df.to_csv(p, index=False)
            log('Saved ' + p)


class BatteryTab(QtWidgets.QWidget):
    def __init__(self, sg, runner, parent=None):
        super().__init__(parent)
        self.sg = sg
        self.runner = runner
        self._file = {}             # seg -> chosen battery file
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QGroupBox('LiveRF battery')
        left.setMaximumWidth(290)
        ll = QtWidgets.QVBoxLayout(left)
        ll.addWidget(QtWidgets.QLabel('Battery recording (…_PREF<n>)'))
        self.seg_box = QtWidgets.QComboBox()
        self.seg_box.currentIndexChanged.connect(self._seg_changed)
        ll.addWidget(self.seg_box)
        ll.addWidget(QtWidgets.QLabel('Battery file'))
        self.file_lbl = QtWidgets.QLabel('–')
        self.file_lbl.setWordWrap(True)
        self.file_lbl.setStyleSheet('color:#444; font-size:9pt')
        ll.addWidget(self.file_lbl)
        bf = QtWidgets.QPushButton('Choose file…')
        bf.clicked.connect(self.choose_file)
        ll.addWidget(bf)
        self.align_btn = QtWidgets.QPushButton('Align battery')
        self.align_btn.setStyleSheet('font-weight:bold; padding:6px')
        self.align_btn.clicked.connect(self.align)
        ll.addWidget(self.align_btn)
        be = QtWidgets.QPushButton('Export columns for clustering')
        be.setToolTip('Write clustering_export/battery_units.csv (pref_* and label columns); '
                      'joined into the pooled table by unit')
        be.clicked.connect(self.export)
        ll.addWidget(be)
        self.status = QtWidgets.QLabel('')
        self.status.setWordWrap(True)
        ll.addWidget(self.status)
        note = QtWidgets.QLabel('Trial i = TTL edge i (rising and falling). Onsets are photodiode-corrected '
                                'when the patch step is found. Units get the target their RF lies in '
                                '(RFM of this sorting), else the target whose channels are next to their '
                                'peak channel. Settings: Session settings > LiveRF battery.')
        note.setWordWrap(True); note.setStyleSheet('color:#666')
        ll.addWidget(note)
        ll.addStretch(1)
        lay.addWidget(left)

        from .tabs import SubTabs
        self.tabs = SubTabs(sg)
        t = self.tabs
        t.add('Alignment', lambda fig, s: battery_plots.alignment(fig, s, self.seg()), (),
              'Trials per target in played order, TTL → photodiode delay and onset spacing check.')
        t.add('Targets and units', lambda fig, s: battery_plots.targets_map(fig, s, self.seg()), (),
              'Target locations, unit RF centres and probe positions, coloured by assigned target.')
        self.unit_panel = t.add('Unit', lambda fig, s, **kw: battery_plots.unit_panel(fig, s, self.seg(), **kw), [
            P('unit', 'Unit', 'unit', choices=self._units),
            P('target', 'Target', 'choice', 'assigned', choices=self._targets),
            P('sigma', 'Smoothing (bins)', 'float', 2.0), P('bin_ms', 'Bin (ms)', 'float', 10.0)],
            'Rasters + PSTHs per label, pairs together; grey = response window. ← → step units.', auto=True)
        t.add('Pairs', lambda fig, s, **kw: battery_plots.pairs_scatter(fig, s, self.seg(), **kw),
              [P('only_responsive', 'Responsive units only', 'bool', False)],
              'Preferred vs opposite response per unit, and the index distribution.')
        self.table = PopulationTable(self)
        self.table.unit_activated.connect(self.show_unit)
        t.panels.append(self.table)
        t.addTab(self.table, 'Population table')
        t.currentChanged.connect(lambda i: t.widget(i) is self.table and self.table.redraw())
        lay.addWidget(t, 1)

    # ------------------------------------------------------------------
    def seg(self):
        return self.seg_box.currentData() or self.seg_box.currentText()

    def _units(self, sess):
        try:
            bat = B.load(sess, self.seg())
        except Exception:
            return []
        d = sess.unit_depths
        out = []
        for u in sess.good_ids_by_depth:
            tid = bat.unit_target(u) or '–'
            out.append((int(u), 'u{}  {:.0f}µm  {}'.format(u, d.get(u, np.nan), tid)))
        with_t = [o for o in out if not o[1].endswith('–')]
        return with_t + [o for o in out if o[1].endswith('–')]

    def _targets(self, sess):
        try:
            return ['assigned'] + B.load(sess, self.seg()).target_ids
        except Exception:
            return ['assigned']

    def refresh(self):
        sess = self.sg()
        cur = self.seg()
        try:
            segs = B.battery_segments(sess)
        except Exception as e:
            segs = []
            self.status.setText('Battery segments: {}'.format(e))
        self.seg_box.blockSignals(True)
        self.seg_box.clear()
        for s in segs:
            self.seg_box.addItem('{}  ({})'.format(s['seg'], s['layout']), s['seg'])
        i = self.seg_box.findData(cur)
        self.seg_box.setCurrentIndex(max(0, i))
        self.seg_box.blockSignals(False)
        if not segs:
            self.status.setText('No battery recording in this session. Battery runs are named …_PREF<n> '
                                '(SpikeGLX: run step 0A; Open Ephys: open the Neuropixels Viewer prepared folder).')
        self._seg_changed()

    def _seg_changed(self, *_):
        sess = self.sg()
        seg = self.seg()
        if not seg:
            self.file_lbl.setText('–'); return
        try:
            bat = B.load(sess, seg)
            self.file_lbl.setText(bat.res['file'])
            self.status.setText('Aligned: {} trials, {} targets, {} units with a target.{}'.format(
                bat.res['n_used'], len(bat.targets), sum(1 for a in bat.assign.values() if a.get('target')),
                ''.join('\n⚠ ' + w for w in bat.warnings)))
        except Exception:
            try:
                files = self._file.get(seg) and [self._file[seg]] or \
                    B.find_battery_files(sess.cfg, B.get_segment(sess, seg))
            except Exception:
                files = []
            self.file_lbl.setText(files[0] if len(files) == 1 else
                                  ('{} matching files – choose one'.format(len(files)) if files else 'not found'))
            self.status.setText('Not aligned yet.')
        self.tabs.refresh()

    def choose_file(self):
        sess = self.sg()
        start = sess.cfg.get('battery_dir') or sess.cfg.save_dir or os.path.expanduser('~')
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'LiveRF battery file', start,
                                                     'LiveRF battery (*_LiveRF_battery.json);;JSON (*.json)')
        if p:
            self._file[self.seg()] = p
            self.file_lbl.setText(p)

    def align(self):
        sess = self.sg()
        seg = self.seg()
        if not seg:
            show_error(self, 'Battery', 'No battery recording (…_PREF<n>) in this session.')
            return
        path = self._file.get(seg)
        if not path:
            try:
                files = B.find_battery_files(sess.cfg, B.get_segment(sess, seg))
            except Exception as e:
                show_error(self, 'Battery', str(e)); return
            if len(files) > 1:
                p, ok = QtWidgets.QInputDialog.getItem(self, 'Several battery files match',
                                                       'Battery file for {}:'.format(seg), files, 0, False)
                if not ok:
                    return
                path = p
                self._file[seg] = p

        def done(_):
            self._seg_changed()
            self.tabs.setCurrentIndex(0)
            self.tabs.panels[0].redraw()
        self.runner.run('Align battery {}'.format(seg),
                        lambda s, log=print, progress=None: B.align(s, seg, path, log), sess, on_done=done)

    def export(self):
        sess = self.sg()
        self.runner.run('Export battery columns', lambda s, log=print, progress=None: B.export(s, log), sess)

    def show_unit(self, u):
        self.tabs.setCurrentWidget(self.unit_panel)
        self.unit_panel.refresh_choices()
        self.unit_panel.form.set_value('unit', int(u))
        self.unit_panel.redraw()
