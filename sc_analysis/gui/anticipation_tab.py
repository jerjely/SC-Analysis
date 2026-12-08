"""Anticipation tab: responses before a moving stimulus reaches the RF (bars, sweeps, LiveRF moves)."""
import os

from PySide6 import QtCore, QtWidgets

from ..core import anticipation as A
from ..plots import anticipation_plots as AP
from .battery_tab import DataFrameModel
from .common import Param as P, log, unit_choices


class AnticipationTable(QtWidgets.QWidget):
    unit_activated = QtCore.Signal(int, str)

    def __init__(self, sg, runner, parent=None):
        super().__init__(parent)
        self.sg, self.runner = sg, runner
        self.title = 'Table'
        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.family = QtWidgets.QComboBox()
        self.family.addItems(['all'] + list(A.FAMILIES))
        self.only = QtWidgets.QCheckBox('Anticipatory only')
        b = QtWidgets.QPushButton('Compute')
        b.setToolTip('Analyse every unit with an RF (or battery target) and every moving stimulus')
        b.clicked.connect(self.compute)
        sv = QtWidgets.QPushButton('Save CSV…'); sv.clicked.connect(self.save_csv)
        ex = QtWidgets.QPushButton('Export for clustering')
        ex.setToolTip('clustering_export/anticipation_units.csv, joined into the pooled table by unit')
        ex.clicked.connect(self.export)
        for w in (b, QtWidgets.QLabel('Stimulus'), self.family, self.only):
            row.addWidget(w)
        row.addStretch(1); row.addWidget(sv); row.addWidget(ex)
        lay.addLayout(row)
        self.view = QtWidgets.QTableView()
        self.model = DataFrameModel()
        self.proxy = QtCore.QSortFilterProxyModel(); self.proxy.setSourceModel(self.model)
        self.proxy.setSortRole(QtCore.Qt.UserRole)
        self.view.setModel(self.proxy); self.view.setSortingEnabled(True)
        self.view.setAlternatingRowColors(True)
        self.view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.view.doubleClicked.connect(self._dbl)
        lay.addWidget(self.view, 1)
        self.text = QtWidgets.QLabel('Press Compute.')
        self.text.setWordWrap(True)
        lay.addWidget(self.text)
        self.family.currentIndexChanged.connect(self.redraw)
        self.only.toggled.connect(self.redraw)

    def refresh_choices(self):
        pass

    def compute(self):
        sess = self.sg()

        def done(df):
            sess.cache['antic_table'] = df
            self.redraw()
        self.runner.run('Anticipation', lambda s, log=print, progress=None: A.table(s), sess, on_done=done)

    def redraw(self):
        sess = self.sg()
        df = sess.cache.get('antic_table')
        if df is None:
            self.model.set(None); self.text.setText('Press Compute.'); return
        d = df.drop(columns=['sort', 'key'])
        f = self.family.currentText()
        if f != 'all':
            d = d[d['family'] == f]
        if self.only.isChecked():
            d = d[d['anticipatory']]
        self.model._alpha = float(sess.cfg.get('battery_alpha', 0.05))
        self.model.set(d.reset_index(drop=True))
        self.view.resizeColumnsToContents()
        self.text.setText('{} unit x stimulus rows | {} units anticipatory in at least one stimulus. onset_ms = '
                          'response onset relative to RF entry (negative = before the stimulus edge reaches the RF). '
                          'Double-click a row to open the unit.'.format(
                              len(df), df.loc[df['anticipatory'], 'unit'].nunique()))

    def _dbl(self, idx):
        d = self.model.df
        if d is not None:
            r = d.iloc[self.proxy.mapToSource(idx).row()]
            self.unit_activated.emit(int(r['unit']), str(r['family']))

    def save_csv(self):
        sess = self.sg()
        df = sess.cache.get('antic_table')
        if df is None:
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save table', os.path.join(sess.cfg.save_dir or '',
                                                     'anticipation.csv'), 'CSV (*.csv)')
        if p:
            df.to_csv(p, index=False); log('Saved ' + p)

    def export(self):
        sess = self.sg()
        self.runner.run('Export anticipation', lambda s, log=print, progress=None: A.export(s, log), sess)


class AnticipationTab(QtWidgets.QWidget):
    def __init__(self, sg, runner, parent=None):
        super().__init__(parent)
        from .tabs import SubTabs
        self.sg = sg
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        t = self.tabs = SubTabs(sg)
        self.unit_panel = t.add('Unit', AP.unit_panel, [
            P('unit', 'Unit', 'unit', choices=self._units),
            P('family', 'Stimulus', 'choice', 'Sweeps', choices=AP.families),
            P('eye', 'Correct for eye position', 'bool', True),
            P('sigma', 'Smoothing (bins)', 'float', 2.0)],
            'Spikes aligned to the moment the stimulus edge reaches the RF (red line); green = centre crossing, '
            '▸ = stimulus onset. Photodiode / scan-out and eye corrections: Session settings > Anticipation. '
            '← → step units.', auto=True)
        t.add('Population', AP.population, [
            P('family', 'Stimulus', 'choice', 'Sweeps', choices=AP.families),
            P('only_responsive', 'Units with an onset only', 'bool', True)],
            'Response onset relative to RF entry for every unit (uses the table: press Compute there first, '
            'otherwise it is computed now).')
        self.table = AnticipationTable(sg, runner)
        self.table.unit_activated.connect(self.show_unit)
        t.panels.append(self.table)
        t.addTab(self.table, 'Table')
        t.currentChanged.connect(lambda i: t.widget(i) is self.table and self.table.redraw())
        lay.addWidget(t)

    def _units(self, sess):
        try:
            rfc = sess.rf_clean
        except Exception:
            rfc = {}
        ids = sess.good_ids_by_depth
        with_rf = [c for c in ids if rfc.get(int(c), {}).get('fit_ok')]
        return unit_choices(sess, with_rf + [c for c in ids if c not in with_rf])

    def refresh(self):
        self.tabs.refresh()

    def show_unit(self, u, family):
        self.tabs.setCurrentWidget(self.unit_panel)
        self.unit_panel.refresh_choices()
        self.unit_panel.form.set_value('family', family)
        self.unit_panel.form.set_value('unit', int(u))
        self.unit_panel.redraw()
