"""SC Analysis look: light workspace, navy chrome and the orange accent of the app icon.

apply(app) once per QApplication: Fusion style + palette + style sheet, plus matching
matplotlib and pyqtgraph defaults so figures and traces look like the rest of the window.
Widgets opt in to roles with setObjectName: 'primary' (main action button), 'hint' (grey help
text), 'header' (session card), 'mono' (log / text output)."""
import sys

NAVY = '#101d3d'
NAVY_2 = '#1b2a52'
ACCENT = '#e8892c'          # icon ring orange
ACCENT_DARK = '#c96f17'
ACCENT_SOFT = '#fdf0e2'
BG = '#f4f5f8'
CARD = '#ffffff'
BORDER = '#d9dde6'
TEXT = '#1d2433'
MUTED = '#6b7385'
OK = '#2e7d32'

# colour cycle for plots: navy, orange, teal, rose, olive, violet, sky, grey
CYCLE = ['#1f3b73', '#e8892c', '#2a9d8f', '#d1495b', '#8a9a3b', '#7b5ea7', '#4aa3df', '#7f7f7f']

_MONO = 'Menlo' if sys.platform == 'darwin' else ('Consolas' if sys.platform == 'win32' else 'DejaVu Sans Mono')

QSS = """
QMainWindow, QDialog {{ background: {BG}; }}
QWidget {{ color: {TEXT}; }}
QToolTip {{ background: {NAVY}; color: white; border: none; padding: 5px 7px; border-radius: 4px; }}

/* ---- tabs ---------------------------------------------------------------- */
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 6px; background: {CARD}; top: -1px; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 7px 12px; margin-right: 2px;
               border: none; border-bottom: 3px solid transparent; }}
QTabBar::tab:hover {{ color: {TEXT}; border-bottom: 3px solid {BORDER}; }}
QTabBar::tab:selected {{ color: {NAVY}; font-weight: 600; border-bottom: 3px solid {ACCENT}; }}
QTabBar::scroller {{ width: 22px; }}

/* ---- buttons ------------------------------------------------------------- */
QPushButton {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px; padding: 5px 12px;
              min-height: 18px; }}
QPushButton:hover {{ border-color: {ACCENT}; background: {ACCENT_SOFT}; }}
QPushButton:pressed {{ background: #f8dfc4; }}
QPushButton:disabled {{ color: #a3a9b6; background: #eef0f4; border-color: #e3e6ec; }}
QPushButton:default {{ border-color: {NAVY_2}; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border: 1px solid {ACCENT_DARK}; font-weight: 600;
                      padding: 6px 14px; }}
QPushButton#primary:hover {{ background: {ACCENT_DARK}; }}
QPushButton#primary:disabled {{ background: #f0c79d; border-color: #f0c79d; }}
QToolButton {{ border: 1px solid transparent; border-radius: 5px; padding: 3px; }}
QToolButton:hover {{ border-color: {BORDER}; background: {ACCENT_SOFT}; }}

/* ---- inputs -------------------------------------------------------------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit, QListWidget, QTreeWidget,
QTableView, QTableWidget, QListView {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 5px; selection-background-color: {NAVY_2};
    selection-color: white; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ padding: 3px 6px; min-height: 18px; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{
    border: 1px solid {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox::down-arrow {{ image: url("{RES}/arrow_down.svg"); width: 10px; height: 6px; }}
QAbstractSpinBox {{ padding-right: 18px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border; width: 16px;
    border-left: 1px solid {BORDER}; background: #f6f7fa; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; border-top-right-radius: 5px; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; border-bottom-right-radius: 5px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {ACCENT_SOFT}; }}
QAbstractSpinBox::up-arrow {{ image: url("{RES}/arrow_up.svg"); width: 8px; height: 5px; }}
QAbstractSpinBox::down-arrow {{ image: url("{RES}/arrow_down.svg"); width: 8px; height: 5px; }}
QComboBox QAbstractItemView {{ border: 1px solid {BORDER}; selection-background-color: {ACCENT_SOFT};
                              selection-color: {TEXT}; outline: none; }}
QCheckBox, QRadioButton {{ spacing: 6px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 14px; height: 14px; }}
QCheckBox::indicator {{ border: 1px solid #aab1c0; border-radius: 3px; background: {CARD}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT_DARK};
    image: url("{RES}/check.svg"); }}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QHeaderView::section {{ background: #eceff4; color: {TEXT}; border: none; border-right: 1px solid {BORDER};
                       border-bottom: 1px solid {BORDER}; padding: 4px 6px; font-weight: 600; }}
QTableView {{ gridline-color: #eceff4; alternate-background-color: #f8f9fb; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 6px; margin-top: 12px; padding-top: 6px;
            background: {CARD}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {NAVY}; font-weight: 600; }}
QProgressBar {{ border: 1px solid {BORDER}; border-radius: 5px; background: #eceff4; text-align: center;
               height: 14px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; margin: -6px 0; border-radius: 7px; }}

/* ---- docks, menus, scroll bars ------------------------------------------ */
QDockWidget {{ color: white; }}
QDockWidget::title {{ background: {NAVY}; color: white; padding: 6px 8px; font-weight: 600; }}
QMenuBar {{ background: {NAVY}; color: #dfe5f2; padding: 2px; }}
QMenuBar::item {{ background: transparent; padding: 4px 10px; border-radius: 4px; }}
QMenuBar::item:selected {{ background: {NAVY_2}; color: white; }}
QMenu {{ background: {CARD}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 5px 22px 5px 14px; border-radius: 4px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; color: {TEXT}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 6px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{ background: #c4cad6; border-radius: 4px;
    min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: #9aa3b5; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: {BG}; }}
QStatusBar {{ background: {CARD}; border-top: 1px solid {BORDER}; color: {MUTED}; }}

/* ---- roles ---------------------------------------------------------------- */
QLabel#hint {{ color: {MUTED}; }}
QLabel#header {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {NAVY_2}, stop:1 {NAVY});
                color: white; font-weight: 600; padding: 10px 10px; border-radius: 6px; }}
QLabel#title {{ color: {NAVY}; font-weight: 600; font-size: 11pt; }}
QPlainTextEdit#mono, QTextEdit#mono {{ font-family: "{MONO}"; font-size: 9pt; background: #fbfbfd; }}
"""


def _res_dir():
    import os
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'resources').replace('\\', '/')


def style_sheet():
    return QSS.format(RES=_res_dir(), BG=BG, CARD=CARD, BORDER=BORDER, TEXT=TEXT, MUTED=MUTED, NAVY=NAVY, NAVY_2=NAVY_2,
                      ACCENT=ACCENT, ACCENT_DARK=ACCENT_DARK, ACCENT_SOFT=ACCENT_SOFT, MONO=_MONO)


def palette():
    from PySide6 import QtGui
    p = QtGui.QPalette()
    c = QtGui.QColor
    p.setColor(QtGui.QPalette.Window, c(BG))
    p.setColor(QtGui.QPalette.WindowText, c(TEXT))
    p.setColor(QtGui.QPalette.Base, c(CARD))
    p.setColor(QtGui.QPalette.AlternateBase, c('#f8f9fb'))
    p.setColor(QtGui.QPalette.Text, c(TEXT))
    p.setColor(QtGui.QPalette.Button, c(CARD))
    p.setColor(QtGui.QPalette.ButtonText, c(TEXT))
    p.setColor(QtGui.QPalette.Highlight, c(NAVY_2))
    p.setColor(QtGui.QPalette.HighlightedText, c('#ffffff'))
    p.setColor(QtGui.QPalette.ToolTipBase, c(NAVY))
    p.setColor(QtGui.QPalette.ToolTipText, c('#ffffff'))
    p.setColor(QtGui.QPalette.Link, c(ACCENT_DARK))
    p.setColor(QtGui.QPalette.PlaceholderText, c('#9aa1b0'))
    for role in (QtGui.QPalette.WindowText, QtGui.QPalette.Text, QtGui.QPalette.ButtonText):
        p.setColor(QtGui.QPalette.Disabled, role, c('#a3a9b6'))
    return p


def matplotlib_style():
    import matplotlib as mpl
    from cycler import cycler
    mpl.rcParams.update({
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'axes.edgecolor': '#59617a', 'axes.linewidth': 0.8, 'axes.labelcolor': TEXT,
        'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlecolor': NAVY, 'axes.labelsize': 9,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.prop_cycle': cycler(color=CYCLE),
        'axes.grid': False, 'grid.color': '#e6e9ef', 'grid.linewidth': 0.6,
        'xtick.color': '#59617a', 'ytick.color': '#59617a', 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'xtick.major.size': 3, 'ytick.major.size': 3, 'legend.fontsize': 8, 'legend.frameon': False,
        'font.size': 9, 'lines.linewidth': 1.2, 'image.cmap': 'viridis',
        'pdf.fonttype': 42, 'ps.fonttype': 42,   # editable text in saved EPS / PDF
    })


def pyqtgraph_style():
    # the trace viewer keeps pyqtgraph's dark background (SpikeGLX-like); nothing global here
    return None


_applied = set()


def apply(app=None):
    """Idempotent: style the QApplication and the plotting libraries."""
    from PySide6 import QtWidgets, QtGui
    app = app or QtWidgets.QApplication.instance()
    if app is None or id(app) in _applied:
        return
    _applied.add(id(app))
    app.setStyle('Fusion')
    app.setPalette(palette())
    f = app.font()
    if f.pointSizeF() < 9.5:
        f.setPointSizeF(9.5 if sys.platform != 'darwin' else 12.5)
        app.setFont(f)
    app.setStyleSheet(style_sheet())
    QtGui.QPixmapCache.clear()
    matplotlib_style()
    pyqtgraph_style()
