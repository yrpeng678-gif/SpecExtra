"""SpecExtra desktop interface; uses the existing framework without changing algorithms."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import time
from uuid import uuid4
import queue
import subprocess
import sys
import threading
import traceback
import webbrowser
from specextra_config import project_path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
NAME = 'Chemical Literature Spectrum Recognition and Data Extraction V1.0'


# ============================================================
# System configuration: set once and load automatically at startup.
# Model paths can be absolute (use r"..." on Windows) or relative to the project root.
# Select input documents in the Workspace. The application manages all processing files automatically.
# ============================================================
SYSTEM_CONFIG = {
    # 1. Local model weights (use your actual installation paths)
    'layout_model': project_path("SPECEXTRA_LAYOUT_MODEL", "models/doclayout_yolo_docstructbench_imgsz1024.pt"),
    'classifier_model': project_path("SPECEXTRA_CLASSIFIER_MODEL", "models/class.pt"),
    'segmentation_model': project_path("SPECEXTRA_SEGMENTATION_MODEL", "models/spectra_segmentation_best.pt"),
    'device': os.getenv('SPECEXTRA_DEVICE', '0'),

    # 2. API services
    # API keys are read from environment variables first. Keep real keys out of shared source code.
    # Keep the two key fields below empty when publishing to GitHub.
    'dashscope_api_key': '',
    'metachat_api_key': '',
    'dashscope_base_url': os.getenv('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1'),
    'metachat_base_url': os.getenv('METACHAT_BASE_URL', 'https://llm-api.mmchat.xyz/v1'),
    'classification_model': os.getenv('SPECEXTRA_CLASSIFICATION_MODEL', 'qwen3.8-flash'),
    'model': os.getenv('SPECEXTRA_ANALYSIS_MODEL', 'gpt-4o'),

    # 3. Runtime parameters
    'max_tokens': 16000,
    'timeout': 180,                # Seconds
    'start_step': 0,               # 0 = auto-resume; 1–9 = start at a specified step
    'overwrite': False,            # Rerun deep parsing for selected spectral types
}

def resolve_model_path(value):
    """Resolve relative weight paths against the project root, not the working directory."""
    if not value:
        return ''
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return str(path.resolve())


def build_defaults():
    """Prepopulate the editable interface from the startup configuration."""
    defaults = {'source': ''}

    for key, value in SYSTEM_CONFIG.items():
        if key not in ('start_step', 'overwrite'):
            defaults[key] = str(value)

    for key in (
        'layout_model',
        'classifier_model',
        'segmentation_model'
    ):
        defaults[key] = resolve_model_path(defaults[key].strip())

    for key, env_name in (
        ('dashscope_api_key', 'DASHSCOPE_API_KEY'),
        ('metachat_api_key', 'METACHAT_API_KEY'),
    ):
        defaults[key] = (
            os.getenv(env_name, '').strip()
            or defaults[key].strip()
        )

    return defaults


def storage_root():
    """Private application data location; never ask the user for an output folder."""
    override = os.getenv('SPECEXTRA_WORK_DIR', '').strip()
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform.startswith('win'):
        base = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
    elif sys.platform == 'darwin':
        base = Path.home() / 'Library' / 'Application Support'
    else:
        base = Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local' / 'share')
    return (base / 'SpecExtra' / 'runs').resolve()


def task_identity(source, mode, recursive=False):
    """Distinguish documents with the same filename and different batch scopes."""
    path = str(Path(source).expanduser().resolve())
    return os.path.normcase(path), mode, bool(recursive and mode == 'batch')


def task_fingerprint(source, mode, recursive=False):
    identity = task_identity(source, mode, recursive)
    return sha256(json.dumps(identity, ensure_ascii=False).encode('utf-8')).hexdigest()[:16]


def task_storage(source, mode, recursive=False):
    # Never use the entire paper title or a long timestamp in a working path.
    return storage_root() / task_fingerprint(source, mode, recursive)


def latest_run(source, mode, recursive=False):
    """Read the newest short-path run, without creating directories."""
    base = task_storage(source, mode, recursive)
    if not base.is_dir():
        return None
    candidates = [
        p for p in base.iterdir()
        if p.is_dir() and re.fullmatch(r'r[0-9a-f]{15}', p.name)
    ]
    return max(candidates, key=lambda p: p.name, default=None)


def new_run(source, mode, recursive=False):
    """16-character, time-sortable run ID with a random collision suffix."""
    timestamp = time.time_ns() // 1_000_000
    return task_storage(source, mode, recursive) / f'r{timestamp:011x}{uuid4().hex[:4]}'


def legacy_latest_run(source, mode, recursive=False):
    """Find runs created by the preceding GUI version, if any."""
    fingerprint = task_fingerprint(source, mode, recursive)
    name = re.sub(r'[^A-Za-z0-9_-]+', '_', Path(source).stem).strip('_-')[:40] or 'document'
    base = storage_root() / f'{name}_{fingerprint}'
    if not base.is_dir():
        return None
    candidates = [p for p in base.iterdir() if p.is_dir() and p.name.startswith('run_')]
    return max(candidates, key=lambda p: p.name, default=None)


def can_reuse_legacy(run, mode):
    if run is None:
        return False
    return ((run / '_PIPELINE_STATE.json').is_file() if mode == 'single'
            else (run / '_BATCH_RUNS').is_dir())


def extended_path(path):
    """Use a Windows extended-length path only for copying old cached files."""
    value = str(Path(path).absolute())
    sep = chr(92)
    prefix = sep * 2 + '?' + sep
    if os.name != 'nt' or value.startswith(prefix):
        return value
    if value.startswith(sep * 2):
        return prefix + 'UNC' + sep + value[2:]
    return prefix + value


def copy_legacy_run(previous, destination):
    """Copy cached results into a short path; preserve the original as backup."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / ('.m' + uuid4().hex[:8])
    try:
        shutil.copytree(extended_path(previous), extended_path(staging))
        # Publish only a fully copied run, never an incomplete migration.
        if destination.exists():
            raise FileExistsError(str(destination))
        staging.rename(destination)
    except Exception:
        if staging.is_dir():
            shutil.rmtree(extended_path(staging), ignore_errors=True)
        raise


def validate_path_budget(out, source, mode, recursive, target_types):
    """Detect likely Windows MAX_PATH failures before spending API tokens."""
    if os.name != 'nt':
        return
    # Conservative estimate based on this project's adapter-cache layout.
    # A long cache key, temporary suffix and spectrum identifier are included.
    longest = max(target_types, key=len)
    normalized = re.sub(r'[^A-Za-z0-9]', '', longest)
    suffix = (Path('_TYPE_ANALYSIS') / normalized / 'Spectra'
              / longest / (longest + '_9999')
              / ('_cache_' + longest.lower() + '_fulltext_object_' + '0'*24 + '.json.tmp'))
    roots = [out]
    if mode == 'batch':
        paths = source.rglob('*') if recursive else source.iterdir()
        roots = [out / p.relative_to(source).parent / (p.stem + '_SpecExtra13')
                 for p in paths if p.is_file() and p.suffix.lower() == '.pdf']
    estimated = max((len(str(p / suffix)) for p in roots), default=0)
    if estimated >= 259:
        raise ValueError(
            f'The predicted Windows processing path is too long ({estimated} characters). '
            'Use a shorter PDF name or batch folder hierarchy, or set SPECEXTRA_WORK_DIR '
            'to a short writable path before starting the app.'
        )


def worker():
    """Run in a separate interpreter. Credentials arrive through stdin, not arguments."""
    cfg = json.load(sys.stdin)
    keys = [cfg.get('dashscope_api_key', ''), cfg.get('metachat_api_key', '')]
    class RedactedStream:
        def __init__(self, original): self.original = original
        def write(self, value):
            for key in keys:
                if key: value = value.replace(key, '[REDACTED]')
            return self.original.write(value)
        def flush(self): self.original.flush()
        def __getattr__(self, name): return getattr(self.original, name)
    sys.stdout = RedactedStream(sys.stdout)
    sys.stderr = RedactedStream(sys.stderr)
    try:
        from check_project import check_project
        check_project()
        from SpecExtra_framework import run_single_paper, run_batch
        mode = cfg.pop('mode')
        source = cfg.pop('source')
        output = cfg.pop('output')
        recursive = cfg.pop('recursive')
        if mode == 'batch':
            rows = run_batch(source, output, recursive=recursive, **cfg)
            states = [r.get('status', '') for r in rows]
            print('[GUI_RESULT] ' + json.dumps(states, ensure_ascii=False), flush=True)
            return 130 if 'INTERRUPTED' in states else 1 if 'FAILED' in states else 0
        result = run_single_paper(source, output, **cfg)
        state = result.get('status', '')
        print('[GUI_RESULT] ' + json.dumps(state, ensure_ascii=False), flush=True)
        return 1 if state == 'FAILED' else 0
    except Exception as exc:
        print(f'[GUI_ERROR] {type(exc).__name__}: {exc}', flush=True)
        traceback.print_exc()
        return 1


def main():
    from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
        QHBoxLayout, QGridLayout, QFormLayout, QLabel, QPushButton, QLineEdit,
        QComboBox, QCheckBox, QPlainTextEdit, QStackedWidget, QScrollArea,
        QFileDialog, QMessageBox, QFrame, QProgressBar)

    from spectrum_viewer import StageViewer, StageMonitor
    from result_visualizer import PAGES, count_data_cards

    types = {'MS':('MS','Mass Spectrometry'), 'UV_VIS':('UV–Vis','UV–Visible\nSpectroscopy'),
        'TRANSIENT_ABSORPTION':('TA','Transient Absorption'), 'NMR':('NMR','Nuclear Magnetic\nResonance'),
        'PL':('PL','Photoluminescence'), 'XPS':('XPS','X-ray Photoelectron\nSpectroscopy'), 'CD':('CD','Circular Dichroism'),
        'PXRD':('PXRD','Powder X-ray\nDiffraction'), 'IR':('IR','Infrared Spectroscopy'),
        'LIFETIME_DECAY':('Lifetime','Lifetime Decay'), 'EPR':('EPR','Electron Paramagnetic\nResonance'),
        'AES':('AES','Auger Electron\nSpectroscopy'), 'RAMAN':('Raman','Raman Spectroscopy')}
    WORKSPACE, MONITOR, SETTINGS, HELP = range(4)
    FIRST_STAGE = 4
    RESULTS = FIRST_STAGE + len(PAGES) - 1
    defaults = build_defaults()
    app = QApplication(sys.argv)
    app.setFont(QFont('Segoe UI',10))
    app.setStyle('Fusion')
    app.setStyleSheet('''
    QWidget {background:#F3F6FA;color:#21354B;font-size:13px;}
    QFrame#sidebar {background:#152C46;}
    QFrame#sidebar QLabel {background:transparent;color:#DCE9F7;}
    QPushButton[nav="true"] {background:transparent;color:#B9CDE1;border:0;text-align:left;padding:8px 12px;border-radius:8px;}
    QPushButton[nav="true"]:checked {background:#2D5078;color:white;font-weight:bold;}
    QPushButton[nav="true"]:hover {background:#284663;}
    QFrame#card {background:white;border:1px solid #E1E8F0;border-radius:12px;}
    QFrame#card QLabel,QFrame#card QCheckBox {background:transparent;}
    QLabel[role="title"] {font-size:25px;font-weight:bold;color:#183653;}
    QLabel[role="section"] {font-size:16px;font-weight:bold;color:#254563;}
    QLabel[role="muted"] {color:#718399;font-size:12px;}
    QLabel[role="metric"] {font-size:29px;font-weight:bold;color:#245A9B;}
    QPushButton {background:white;border:1px solid #CCD8E6;border-radius:7px;padding:9px 15px;}
    QPushButton:hover {background:#EAF2FB;border-color:#82A9D4;}
    QPushButton:disabled {color:#A0AAB7;background:#E8EDF3;}
    QPushButton#primary {background:#2462A4;color:white;border:none;font-weight:bold;padding:12px 20px;}
    QPushButton#primary:hover {background:#3476B9;}
    QPushButton#primary:disabled {background:#9AAEC4;}
    QPushButton[typeCard="true"] {text-align:left;background:#F8FAFD;border:1px solid #E1E8F0;padding:12px;min-height:40px;}
    QPushButton[typeCard="true"]:checked {background:#E8F2FF;border:1px solid #528CCB;color:#20558D;}
    QLineEdit,QComboBox {background:white;border:1px solid #CCD8E6;border-radius:6px;padding:8px;min-height:20px;}
    QLineEdit:focus {border:1px solid #3476B9;}
    QPlainTextEdit,QTreeWidget {background:white;border:1px solid #DFE7EF;border-radius:8px;}
    QHeaderView::section {background:#EAF0F7;border:0;padding:9px;font-weight:bold;}
    QProgressBar {background:#E2E9F2;border:none;border-radius:5px;height:10px;text-align:center;}
    QProgressBar::chunk {background:#3476B9;border-radius:5px;}
    QScrollArea {border:none;background:transparent;}
    ''')

    def label(text, role=None):
        w=QLabel(text); w.setWordWrap(True)
        if role: w.setProperty('role',role)
        return w
    def card(title=None):
        w=QFrame(); w.setObjectName('card'); lay=QVBoxLayout(w)
        lay.setContentsMargins(18,16,18,16); lay.setSpacing(12)
        if title: lay.addWidget(label(title,'section'))
        return w,lay
    def button(text, fn, primary=False):
        w=QPushButton(text); w.clicked.connect(fn)
        if primary:w.setObjectName('primary')
        return w

    class Window(QMainWindow):
        def __init__(self):
            super().__init__(); self.setWindowTitle(NAME+' | SpecExtra'); self.resize(1440,900); self.setMinimumSize(980,650)
            self.fields={}; self.type_buttons={}; self.proc=None; self.run_output=None; self.keys=[]; self.stopping=False; self.nav=[]; self.pages=[]; self.log_buffer=''; self.run_types=[]; self.last_task=None
            root=QWidget(); self.setCentralWidget(root); outer=QHBoxLayout(root); outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
            side=QFrame(); side.setObjectName('sidebar'); side.setFixedWidth(262); sl=QVBoxLayout(side); sl.setContentsMargins(18,25,18,20); sl.setSpacing(3)
            brand=label('SpecExtra'); brand.setStyleSheet('font-size:27px;font-weight:bold;color:white;'); sl.addWidget(brand); sl.addWidget(label('SPECTRUM INTELLIGENCE  /  V1.0')); sl.addSpacing(12)
            outer.addWidget(side); self.stack=QStackedWidget(); outer.addWidget(self.stack,1)
            for i,(name,sub) in enumerate([('Workspace','Document import and spectrum selection'),('Run Monitor','Task status and live logs'),('Settings','Models, API services, and runtime parameters'),('Help','Features and user guide')]+list(zip(PAGES,('Extracted figures, figure captions, and source PDF pages','Image categories and segmented subfigures','Recognized spectrum types and classification records','Spectra linked to captions and relevant main text','Extracted chemical identities and supporting evidence','Browse and open the generated spectrum data cards')))):
                b=QPushButton(name); b.setProperty('nav',True); b.setCheckable(True); b.clicked.connect(lambda checked=False,j=i:self.switch(j)); sl.addWidget(b); self.nav.append(b)
                page=QWidget(); pl=QVBoxLayout(page); pl.setContentsMargins(28,24,28,24); pl.setSpacing(16); pl.addWidget(label(name,'title')); pl.addWidget(label(sub,'muted'))
                scroll=QScrollArea(); scroll.setWidgetResizable(True); body=QWidget(); bl=QVBoxLayout(body); bl.setContentsMargins(0,0,0,0); bl.setSpacing(15); scroll.setWidget(body); pl.addWidget(scroll,1); self.stack.addWidget(page); self.pages.append(bl)
            # Primary navigation is independent of the processing-step numbers.
            for b in self.nav: sl.removeWidget(b)
            for index in (SETTINGS, WORKSPACE, MONITOR, RESULTS): sl.addWidget(self.nav[index])
            sl.addSpacing(10)
            section=label('INTERMEDIATE OUTPUTS'); section.setStyleSheet('font-size:10px;color:#9BB4CB;font-weight:bold;'); sl.addWidget(section)
            for index in range(FIRST_STAGE, RESULTS): sl.addWidget(self.nav[index])
            sl.addSpacing(8)
            sl.addWidget(self.nav[HELP])
            sl.addStretch(); self.status=label('●  Ready'); sl.addWidget(self.status); sl.addWidget(label('SpecExtra · Research workspace'))
            self.build_home(); self.build_monitor(); self.build_settings(); self.build_help()
            self.stage_views=[]
            for stage in range(len(PAGES)):
                viewer=StageViewer(stage,self.output_path,self.selected_types); self.pages[FIRST_STAGE+stage].addWidget(viewer,1); self.stage_views.append(viewer)
            self.timer=QTimer(self); self.timer.setInterval(3000); self.timer.timeout.connect(self.refresh_active_stage); self.timer.start(); self.switch(WORKSPACE)

        def switch(self,i):
            self.stack.setCurrentIndex(i)
            for j,b in enumerate(self.nav):b.setChecked(j==i)
            if i==MONITOR and hasattr(self,'stage_monitor'):self.stage_monitor.refresh()
            elif i>=FIRST_STAGE and hasattr(self,'stage_views'):self.stage_views[i-FIRST_STAGE].refresh(True)
            if i==WORKSPACE and hasattr(self,'result_metric'): self.update_card_metric()

        def selected_types(self):
            # While running, use the actual submitted configuration rather than edits.
            return list(self.run_types) if self.proc is not None else [k for k,b in self.type_buttons.items() if b.isChecked()]

        def update_card_metric(self):
            self.result_metric.setText(str(count_data_cards(self.output_path(),self.selected_types())))

        def refresh_active_stage(self):
            i=self.stack.currentIndex()
            if i==MONITOR:self.stage_monitor.refresh()
            elif i>=FIRST_STAGE:self.stage_views[i-FIRST_STAGE].refresh()

        def field(self,layout,key,title,kind=None,secret=False):
            e=QLineEdit(defaults[key]); self.fields[key]=e
            if secret:e.setEchoMode(QLineEdit.EchoMode.Password)
            if kind:
                wrap=QWidget(); wrap.setStyleSheet('background:transparent'); row=QHBoxLayout(wrap); row.setContentsMargins(0,0,0,0); row.addWidget(e,1); row.addWidget(button('Browse',lambda:self.browse(key,kind))); layout.addRow(title,wrap)
            else:layout.addRow(title,e)
        def form(self,lay):
            f=QFormLayout(); f.setHorizontalSpacing(16); f.setVerticalSpacing(12); f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow); lay.addLayout(f); return f
        def browse(self,key,kind):
            if kind=='dir' or (kind=='source' and self.mode.currentData()=='batch'):v=QFileDialog.getExistingDirectory(self,'Select Folder','',QFileDialog.Option.DontUseNativeDialog | QFileDialog.Option.ShowDirsOnly)
            else:v=QFileDialog.getOpenFileName(self,'Select File','','PDF (*.pdf)' if kind=='source' else 'Model weights (*.pt);;All files (*)',options=QFileDialog.Option.DontUseNativeDialog)[0]
            if v:
                self.fields[key].setText(v)
        def build_home(self):
            p=self.pages[WORKSPACE]; metrics=QHBoxLayout(); p.addLayout(metrics)
            for title,value in [('Input Documents','0'),('Selected Spectrum Types','1 / 13'),('Data Cards','0')]:
                c,l=card(); l.addWidget(label(title,'muted')); m=label(value,'metric'); l.addWidget(m); metrics.addWidget(c,1)
                if title=='Input Documents':self.doc_metric=m
                elif title=='Selected Spectrum Types':self.type_metric=m
                else:self.result_metric=m
            c,l=card('Document Import'); f=self.form(l); self.mode=QComboBox(); self.mode.addItem('Single PDF','single'); self.mode.addItem('Batch PDF Folder','batch'); f.addRow('Processing Mode',self.mode)
            self.field(f,'source','Input Path','source'); self.recursive=QCheckBox('Include subfolders in batch processing'); f.addRow('',self.recursive); p.addWidget(c)
            self.mode.currentIndexChanged.connect(lambda _:self.fields['source'].clear()); self.fields['source'].textChanged.connect(self.update_metrics); self.recursive.toggled.connect(self.update_metrics)
            c,l=card('Target Spectrum Types'); tools=QHBoxLayout(); tools.addWidget(label('Select the spectrum types for deep parsing','muted')); tools.addStretch(); tools.addWidget(button('Select All',lambda:self.select_all(True))); tools.addWidget(button('Clear All',lambda:self.select_all(False))); l.addLayout(tools)
            grid=QGridLayout(); grid.setSpacing(10); l.addLayout(grid)
            for i,(key,(short,full_name)) in enumerate(types.items()):
                b=QPushButton(short+'\n'+full_name); b.setProperty('typeCard',True); b.setCheckable(True); b.setChecked(key=='MS'); b.toggled.connect(self.update_type_metrics); self.type_buttons[key]=b; grid.addWidget(b,i//3,i%3)
            l.addWidget(label('MS and PXRD use the original specialized modules. The 11 additional types support evidence-constrained metadata parsing and still require validation on real papers.','muted')); p.addWidget(c)
            c,l=card('Start Extraction'); l.addWidget(label('Figure and text extraction  →  Subfigure recognition and classification  →  Chemical information parsing  →  Evidence verification and data cards')); row=QHBoxLayout(); row.addStretch(); row.addWidget(button('View Results',lambda:self.switch(RESULTS))); row.addWidget(button('Settings',lambda:self.switch(SETTINGS))); self.start_btn=button('Start Extraction',self.start,True); row.addWidget(self.start_btn); l.addLayout(row); p.addWidget(c); p.addStretch()
        def select_all(self,v):
            if self.proc is not None:return
            for b in self.type_buttons.values():
                b.blockSignals(True); b.setChecked(v); b.blockSignals(False)
            self.update_type_metrics()
        def update_type_metrics(self,*_):
            self.type_metric.setText(f'{len(self.selected_types())} / {len(types)}')
            self.update_card_metric()
        def update_metrics(self,*_):
            self.type_metric.setText(f'{len(self.selected_types())} / {len(types)}')
            value=self.fields['source'].text().strip(); n=0
            if value:
                path=Path(value)
                if path.is_file() and path.suffix.lower()=='.pdf':n=1
                elif path.is_dir():
                    try:n=sum(x.is_file() and x.suffix.lower()=='.pdf' for x in (path.rglob('*') if self.recursive.isChecked() else path.iterdir()))
                    except OSError:pass
            self.doc_metric.setText(str(n)); self.update_card_metric()
        def build_monitor(self):
            p=self.pages[MONITOR]; c,l=card('Task Status'); self.run_state=label('No task started','section'); l.addWidget(self.run_state); self.progress=QProgressBar(); self.progress.setRange(0,1); self.progress.setValue(0); self.progress.setTextVisible(False); l.addWidget(self.progress); self.stop_btn=button('Stop Task',self.stop); self.stop_btn.setEnabled(False); row=QHBoxLayout(); row.addWidget(button('View Results',lambda:self.switch(RESULTS))); row.addStretch(); self.resume_btn=button('Resume',lambda:self.start('resume')); self.retry_btn=button('Reprocess',lambda:self.start('fresh'),True); row.addWidget(self.resume_btn); row.addWidget(self.retry_btn); row.addWidget(self.stop_btn); l.addLayout(row); self.resume_btn.setEnabled(False); self.retry_btn.setEnabled(False); p.addWidget(c)
            c,l=card('Nine-Step Pipeline Status'); self.stage_monitor=StageMonitor(self.output_path,lambda:self.proc is not None,self.selected_types); l.addWidget(self.stage_monitor); p.addWidget(c)
            c,l=card('Live Execution Log'); self.log=QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMinimumHeight(430); self.log.setStyleSheet('background:#152C46;color:#DCE9F7;font-family:Consolas;font-size:12px;'); self.log.document().setMaximumBlockCount(10000); l.addWidget(self.log); p.addWidget(c,1)
        def build_settings(self):
            p=self.pages[SETTINGS]; c,l=card('Local Models'); f=self.form(l)
            for key,title in [('layout_model','Layout Detection'),('classifier_model','Image Classification'),('segmentation_model','Spectrum Segmentation')]:self.field(f,key,title,'file')
            self.field(f,'device','Compute Device (0 or cpu)'); p.addWidget(c)
            c,l=card('API Configuration'); f=self.form(l)
            for key,title in [('dashscope_api_key','DashScope API Key'),('dashscope_base_url','DashScope Base URL'),('classification_model','Classification Model'),('metachat_api_key','MetaChat API Key'),('metachat_base_url','MetaChat Base URL'),('model','Parsing Model')]:self.field(f,key,title,secret=key.endswith('_api_key'))
            l.addWidget(label('Defaults are loaded from SYSTEM_CONFIG at the top of the script and may be edited for the current session. API keys are read from environment variables first. Never store real keys in public source code.','muted')); p.addWidget(c)
            c,l=card('Runtime Parameters'); f=self.form(l); self.step=QComboBox(); self.step.addItems([str(i) for i in range(10)]); self.step.setCurrentText(str(SYSTEM_CONFIG['start_step'])); f.addRow('Start Step (0 = Auto-resume)',self.step); self.field(f,'max_tokens','Maximum Tokens'); self.field(f,'timeout','Timeout (seconds)'); self.overwrite=QCheckBox('Rerun deep parsing for selected types'); self.overwrite.setChecked(SYSTEM_CONFIG['overwrite']); f.addRow('',self.overwrite); l.addWidget(label('Use Reprocess in Run Monitor to rerun the shared Steps 1–5.','muted')); p.addWidget(c); p.addStretch()
        def build_help(self):
            p=self.pages[HELP]; c,l=card('Getting Started'); l.addWidget(label('1. The startup configuration is loaded automatically. Enter any missing model paths or API keys in Settings, or edit them for the current session.\n\n2. Import a PDF or select a batch folder in Workspace. Processing files are managed automatically.\n\n3. Select the target spectrum types and start extraction.\n\n4. Monitor processing in Run Monitor. Results opens the generated spectrum data cards, filtered to the selected spectrum types.\n\n5. Inspect intermediate outputs or open Results to review generated data cards.')); p.addWidget(c); c,l=card('Scope of Functionality'); l.addWidget(label('Steps 1–5: Figure and text extraction, subfigure processing, spectrum classification, body-text association, and data-entry construction.\n\nSteps 6–9: Local chemical parsing, full-text evidence retrieval, information reconstruction, and HTML data cards.\n\nThe 11 additional adapters still require validation on real papers. Full curve digitization, isotope-envelope matching, and PXRD unit-cell refinement have not yet been implemented.')); p.addWidget(c); p.addStretch()
        def config(self, action="normal"):
            c={k:v.text().strip() for k,v in self.fields.items()}; c['mode']=self.mode.currentData(); src=Path(c['source']).expanduser().resolve() if c['source'] else None
            if not src or (c['mode']=='single' and (not src.is_file() or src.suffix.lower()!='.pdf')) or (c['mode']=='batch' and not src.is_dir()):raise ValueError('Select a valid PDF file or a folder containing documents.')
            c['source']=str(src); c['target_types']=[k for k,b in self.type_buttons.items() if b.isChecked()]
            if not c['target_types']:raise ValueError('Select at least one spectrum type.')
            for k in ('layout_model','classifier_model','segmentation_model'):
                c[k]=resolve_model_path(c[k])
                if not c[k] or not Path(c[k]).is_file():raise ValueError('Select valid model weights: '+k+' (configurable in SYSTEM_CONFIG at the top of the script)')
            for k in ('dashscope_api_key','metachat_api_key','dashscope_base_url','metachat_base_url','classification_model','model','device'):
                if not c[k]:raise ValueError('Enter a value for '+k)
            c.update(start_step=int(self.step.currentText()),max_tokens=int(c['max_tokens']),timeout=float(c['timeout']),recursive=self.recursive.isChecked(),overwrite=self.overwrite.isChecked(),allow_inferred=False)
            if c['max_tokens']<=0 or c['timeout']<=0:raise ValueError('Maximum tokens and timeout must be greater than zero.')
            identity = task_identity(src, c['mode'], c['recursive'])
            reuse_from = None
            # Reprocess creates a new run, while Resume and subsequent normal starts
            # reuse the existing run for the current source.
            if action in ('fresh','resume'):
                if not self.last_task:
                    raise ValueError('No task has been started yet.')
                previous_identity = task_identity(
                    self.last_task['source'], self.last_task['mode'],
                    self.last_task['recursive'],
                )
                if identity != previous_identity:
                    raise ValueError('The input document or batch scope has changed. Return to Workspace to start a new task.')
                previous = Path(self.last_task['output'])
                if action == 'fresh':
                    if QMessageBox.question(
                        self, 'Reprocess',
                        'Restart from Step 1? This will incur additional API costs. Previous results will be preserved.',
                    ) != QMessageBox.StandardButton.Yes:
                        return None
                    out = new_run(src, c['mode'], c['recursive'])
                    c.update(start_step=1, overwrite=False)
                else:
                    out = previous
                    c.update(start_step=0, overwrite=False)
            else:
                # Explicit Step 1 requests a fresh workspace. Step 0 can recover
                # prior cached files after the long-path upgrade.
                out = None if c['start_step'] == 1 else latest_run(src, c['mode'], c['recursive'])
                if out is None:
                    old_run = legacy_latest_run(src, c['mode'], c['recursive'])
                    if c['start_step'] != 1 and can_reuse_legacy(old_run, c['mode']):
                        reuse_from = old_run
                    elif c['start_step'] not in (0, 1):
                        raise ValueError('No previous run exists. Start at Step 0 or Step 1.')
                    out = new_run(src, c['mode'], c['recursive'])
            out = out.resolve()
            if out == ROOT or out == src or out in src.parents or (c['mode'] == 'batch' and src in out.parents):
                raise ValueError('The selected input overlaps the application storage location. Select a narrower input folder.')
            if c['mode'] == 'single' and out.is_dir() and any(out.iterdir()) and not (out / '_PIPELINE_STATE.json').is_file():
                if action == 'resume':
                    raise ValueError('The previous run contains no valid pipeline state. Select Reprocess.')
                if c['start_step'] not in (0, 1):
                    raise ValueError('No valid pipeline state exists. Start at Step 0 or Step 1.')
                out = new_run(src, c['mode'], c['recursive'])
            validate_path_budget(out, src, c['mode'], c['recursive'], c['target_types'])
            if reuse_from is not None:
                # Preserve the original and reuse validated pipeline state/caches.
                # No API calls are made while copying.
                copy_legacy_run(reuse_from, out)
            else:
                out.mkdir(parents=True, exist_ok=True)
            c['output'] = str(out)  # Internal backend argument; not a GUI field.
            return c
        def start(self, action="normal"):
            if self.proc is not None:return
            try:
                if not (ROOT/'SpecExtra_framework.py').is_file():raise ValueError('Place this script in the SpecExtra project root directory.')
                c=self.config(action if isinstance(action,str) else 'normal')
                if c is None:return
            except Exception as e:QMessageBox.warning(self,'Configuration Check',str(e)); return
            self.last_task={k:c[k] for k in ('source','mode','recursive','output')}; self.retry_btn.setEnabled(False); self.resume_btn.setEnabled(False)
            self.run_types=list(c['target_types']); self.keys=[c['dashscope_api_key'],c['metachat_api_key']]; self.run_output=Path(c['output']); self.stopping=False; self.log_buffer=''; self.log.clear(); self.start_btn.setEnabled(False); self.stop_btn.setEnabled(True); self.progress.setRange(0,0); self.run_state.setText('Running · '+', '.join(c['target_types'])); self.status.setText('●  Processing'); self.switch(MONITOR)
            proc=QProcess(self); self.proc=proc;
            for b in self.type_buttons.values(): b.setEnabled(False)
            self.stage_monitor.refresh(); proc.setWorkingDirectory(str(ROOT)); env=QProcessEnvironment.systemEnvironment(); env.insert('PYTHONIOENCODING','utf-8'); env.insert('PYTHONUNBUFFERED','1'); env.remove('DASHSCOPE_API_KEY'); env.remove('METACHAT_API_KEY'); proc.setProcessEnvironment(env); proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            def send():proc.write(json.dumps(c,ensure_ascii=False).encode('utf-8')); proc.closeWriteChannel()
            proc.started.connect(send); proc.readyReadStandardOutput.connect(self.read_log); proc.finished.connect(self.finished); proc.errorOccurred.connect(self.process_error); proc.start(sys.executable,['-u',str(Path(__file__).resolve()),'--worker'])
        def read_log(self):
            if not self.proc:return
            self.log_buffer+=bytes(self.proc.readAllStandardOutput()).decode('utf-8',errors='replace')
            lines=self.log_buffer.split('\n'); self.log_buffer=lines.pop()
            for line in lines:self.append_log(line)
        def append_log(self,line):
            for key in self.keys:
                if key:line=line.replace(key,'[REDACTED]')
            self.log.appendPlainText(line)
        def process_error(self,error):
            if self.proc and error==QProcess.ProcessError.FailedToStart:self.append_log(self.proc.errorString()); self.finished(1,QProcess.ExitStatus.CrashExit)
        def finished(self,code,status):
            if self.proc is None:return
            self.read_log()
            if self.log_buffer:self.append_log(self.log_buffer)
            self.log_buffer=''; self.proc.deleteLater(); self.proc=None
            success=code==0 and status==QProcess.ExitStatus.NormalExit and not self.stopping
            self.progress.setRange(0,1); self.progress.setValue(int(success))
            self.start_btn.setEnabled(True); self.stop_btn.setEnabled(False)
            for b in self.type_buttons.values(): b.setEnabled(True)
            msg='Stopped (results may be incomplete)' if self.stopping else 'Task finished. Review the results.' if success else f'Task failed or partially failed (exit code {code})'
            self.run_state.setText(msg); self.status.setText(msg); self.keys=[]
            self.retry_btn.setEnabled(True); self.resume_btn.setEnabled(True)
            self.update_card_metric(); self.stage_monitor.refresh()
            # Show actual final cards automatically if the user is following the task.
            i=self.stack.currentIndex()
            if success and i==MONITOR:self.switch(RESULTS)
            elif i>=FIRST_STAGE:self.stage_views[i-FIRST_STAGE].refresh(True)
        def stop(self):
            if self.proc and QMessageBox.question(self,'Stop Task','Stopping the background process may leave incomplete files. Stop the task?')==QMessageBox.StandardButton.Yes:
                self.stopping=True; self.stop_btn.setEnabled(False); self.proc.kill()
        def output_path(self):
            """Expose only the current input's managed run to monitor/results."""
            if self.proc is not None:
                return self.run_output
            value = self.fields['source'].text().strip()
            if not value:
                return None
            try:
                source = Path(value).expanduser().resolve()
                mode = self.mode.currentData()
                if (mode == 'single' and (not source.is_file() or source.suffix.lower() != '.pdf')) or (mode == 'batch' and not source.is_dir()):
                    return None
                recursive = self.recursive.isChecked()
                identity = task_identity(source, mode, recursive)
                if self.last_task and self.run_output and identity == task_identity(
                    self.last_task['source'], self.last_task['mode'], self.last_task['recursive'],
                ):
                    return self.run_output
                return latest_run(source, mode, recursive) or legacy_latest_run(source, mode, recursive)
            except (OSError, ValueError, RuntimeError):
                return None
        def closeEvent(self,event):
            if self.proc:QMessageBox.information(self,'Task in Progress','Wait for the task to finish or stop it first.'); event.ignore()
            else:event.accept()
    window=Window(); window.show(); return app.exec()

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':raise SystemExit(worker())
    raise SystemExit(main())

