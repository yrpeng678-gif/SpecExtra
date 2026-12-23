"""Qt result panels. All content is derived from files; never generate example data."""
from pathlib import Path
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QPixmap, QDesktopServices, QPainter, QPen, QColor
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QSplitter,QLabel,QComboBox,QPushButton,QTreeWidget,QTreeWidgetItem,QHeaderView,QPlainTextEdit,QTabWidget,QScrollArea,QFrame,QTextBrowser,QSizePolicy,QLayout,QCheckBox)
from result_visualizer import discover_papers, stage_records, read_text, read_json, dict_json, status_rows, focused_records, STEPS, PAGES, STATE
import json


class ImagePane(QLabel):
    def __init__(self):
        super().__init__('No image available'); self.original=QPixmap(); self.setAlignment(Qt.AlignmentFlag.AlignCenter); self.setMinimumHeight(150); self.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored); self.setStyleSheet('background:white;border:1px solid #DFE7EF;border-radius:8px;')
    def show_image(self,p=None,pix=None):
        self.original=pix if pix is not None else QPixmap(str(p)) if p else QPixmap(); self.update_image()
    def update_image(self):
        if self.original.isNull(): self.clear(); self.setText('No image available for display'); return
        self.setPixmap(self.original.scaled(max(1,self.width()-12),max(1,self.height()-12),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
    def resizeEvent(self,event):
        super().resizeEvent(event); self.update_image()


class SubfigureGallery(QScrollArea):
    """Scrollable gallery with independent, non-collapsing image heights."""
    def __init__(self, paths):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.body = QWidget()
        self.cards = QVBoxLayout(self.body)
        self.cards.setContentsMargins(8, 8, 8, 8)
        self.cards.setSpacing(12)
        self.cards.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.panes = []
        for path in paths:
            card = QFrame()
            card.setStyleSheet('QFrame {background:white;border:1px solid #DFE7EF;border-radius:8px;}')
            layout = QVBoxLayout(card)
            layout.setContentsMargins(8, 8, 8, 8)
            title = QLabel(path.name)
            title.setStyleSheet('border:none;font-weight:bold;color:#254563;')
            layout.addWidget(title)
            pane = ImagePane()
            pane.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            pane.show_image(path)
            pane.setFixedHeight(240)
            layout.addWidget(pane)
            button = QPushButton('Open Original Subfigure')
            button.clicked.connect(lambda checked=False, p=path: open_file(p))
            layout.addWidget(button)
            self.cards.addWidget(card)
            self.panes.append(pane)
        self.cards.addStretch(1)
        self.setWidget(self.body)
        self.fit_images()

    def fit_images(self):
        width = max(1, self.viewport().width() - 48)
        for pane in self.panes:
            pix = pane.original
            height = 220 if pix.isNull() else round(width * pix.height() / max(1, pix.width())) + 12
            pane.setFixedHeight(max(200, min(640, height)))
            pane.update_image()
        self.cards.invalidate()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'panes'):
            self.fit_images()


def open_file(path):
    if path and Path(path).exists(): QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def refill_papers(combo,root):
    old=combo.currentData(); paths=discover_papers(root)
    values=[str(p) for p in paths]
    if values==[combo.itemData(i) for i in range(combo.count())]: return
    combo.blockSignals(True); combo.clear()
    for p in paths:
        state=dict_json(p/STATE); source=Path(state.get('pdf') or p.name).name
        combo.addItem(source+'  |  '+p.name,str(p))
    idx=combo.findData(old); combo.setCurrentIndex(idx if idx>=0 else 0); combo.blockSignals(False)


class StageViewer(QWidget):
    def __init__(self,stage,root_provider,types_provider=None):
        super().__init__(); self.stage=stage; self.root_provider=root_provider; self.types_provider=types_provider; self.records={}; self.current=None; self.signature=None; self.total_records=0; self.scope=None
        layout=QVBoxLayout(self); layout.setContentsMargins(0,0,0,0); layout.setSpacing(12)
        tools=QHBoxLayout(); tools.addWidget(QLabel('Document Task')); self.paper=QComboBox(); tools.addWidget(self.paper,2); self.filter=QComboBox(); self.filter.addItem('All Categories',''); tools.addWidget(self.filter,1); refresh=QPushButton('Refresh'); tools.addWidget(refresh); layout.addLayout(tools)
        self.focus=None
        if stage>=2 and types_provider is not None:
            self.focus=QCheckBox('Show selected spectrum types only'); self.focus.setChecked(True); layout.addWidget(self.focus)
            self.focus.toggled.connect(lambda _=False:self.refresh(True))
        elif stage==0 or stage==1:
            self.filter.setToolTip('These shared figure outputs are not limited to selected spectrum types.')
        self.info=QLabel('Select an existing output directory or start a document task.'); self.info.setWordWrap(True); layout.addWidget(self.info)
        split=QSplitter(Qt.Orientation.Horizontal); layout.addWidget(split,1)
        self.tree=QTreeWidget(); self.tree.setHeaderLabels(['Data Card' if stage==5 else 'Record','Spectrum Type' if stage>=2 else 'Category']); self.tree.header().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch); self.tree.header().setSectionResizeMode(1,QHeaderView.ResizeMode.ResizeToContents); self.tree.setMinimumWidth(240); split.addWidget(self.tree)
        right=QWidget(); rl=QVBoxLayout(right); rl.setContentsMargins(0,0,0,0); self.title=QLabel('Select a record on the left'); self.title.setStyleSheet('font-weight:bold;font-size:17px;'); rl.addWidget(self.title); self.notes=QLabel(''); self.notes.setWordWrap(True); rl.addWidget(self.notes)
        views=QSplitter(Qt.Orientation.Horizontal); rl.addWidget(views,1)
        left=QWidget(); ll=QVBoxLayout(left); ll.setContentsMargins(0,0,0,0); self.image=ImagePane(); ll.addWidget(QLabel('Extracted Image')); ll.addWidget(self.image,1)
        self.image_picker=QComboBox(); ll.addWidget(self.image_picker); self.open_image=QPushButton('Open Original Image'); ll.addWidget(self.open_image); views.addWidget(left)
        self.tabs=QTabWidget(); views.addWidget(self.tabs); views.setSizes([300,730] if stage==5 else [470,560]); split.addWidget(right); split.setSizes([250,830] if stage==5 else [300,780]); self.setMinimumHeight(600)
        refresh.clicked.connect(lambda:self.refresh(True)); self.paper.currentIndexChanged.connect(lambda:self.refresh(True,False)); self.filter.currentIndexChanged.connect(self.populate); self.tree.itemSelectionChanged.connect(self.render); self.image_picker.currentIndexChanged.connect(self.change_image); self.open_image.clicked.connect(lambda:open_file(self.image_picker.currentData()))
    def refresh(self,force=False,discover=True):
        root=self.root_provider()
        if discover: refill_papers(self.paper,root)
        selected=self.paper.currentData()
        if not selected:
            self.records={}; self.signature=None; self.total_records=0; self.scope=None; self.populate(); self.info.setText('No document run directory found. Select an existing output directory or start a task.'); return
        all_records=stage_records(Path(selected),self.stage)
        self.scope=tuple(self.types_provider()) if self.focus is not None and self.focus.isChecked() else None
        self.total_records=len(all_records)
        records=focused_records(all_records,self.scope)
        # Refresh only when the real list or files change. Preserve selection while running.
        def stamp(path):
            try: return path.stat().st_mtime_ns
            except OSError: return 0
        signature=(selected,self.scope,self.total_records,tuple((r.key,r.kind,r.notes,tuple((str(p),stamp(p)) for _,p in r.documents),tuple((str(p),stamp(p)) for p in r.images),stamp(r.image) if r.image else 0,stamp(r.html) if r.html else 0) for r in records))
        if not force and signature==self.signature: return
        self.signature=signature; self.records={r.key:r for r in records}; old=self.filter.currentData(); self.filter.blockSignals(True); self.filter.clear(); self.filter.addItem('All Selected Types' if self.scope is not None else 'All Categories','')
        for typ in sorted({r.kind for r in records if r.kind}): self.filter.addItem(typ,typ)
        idx=self.filter.findData(old); self.filter.setCurrentIndex(max(0,idx)); self.filter.blockSignals(False); self.populate()
    def populate(self,*_):
        item=self.tree.currentItem(); old=item.data(0,Qt.ItemDataRole.UserRole) if item else None; kind=self.filter.currentData(); self.tree.blockSignals(True); self.tree.clear(); chosen=None
        for r in self.records.values():
            if kind and r.kind!=kind: continue
            item=QTreeWidgetItem([r.title,r.kind]); item.setData(0,Qt.ItemDataRole.UserRole,r.key); self.tree.addTopLevelItem(item)
            if r.key==old: chosen=item
        if self.tree.topLevelItemCount(): self.tree.setCurrentItem(chosen or self.tree.topLevelItem(0))
        self.tree.blockSignals(False)
        noun='Data cards' if self.stage==5 else 'Records'
        if self.scope is not None:
            scope_text='Selected types: '+(', '.join(self.scope) if self.scope else 'None')
            count_text=f'{noun}: {len(self.records)}  ·  Displayed: {self.tree.topLevelItemCount()}  ·  {scope_text}'
        else:
            count_text=f'{noun}: {self.total_records}  ·  Displayed: {self.tree.topLevelItemCount()}'
        if not self.records:
            if self.scope is not None and not self.scope:
                count_text+='  |  Select spectrum types in Workspace.'
            elif self.total_records:
                count_text+='  |  No matching records. Clear the selected-types filter to inspect other types.'
            else:
                count_text+='  |  No output available yet. Check Run Monitor.'
        self.info.setText(count_text); self.render()
    def add_text(self,title,text):
        box=QPlainTextEdit(); box.setReadOnly(True); box.setPlainText(text); self.tabs.addTab(box,title)
    def render(self):
        item=self.tree.currentItem(); r=self.records.get(item.data(0,Qt.ItemDataRole.UserRole)) if item else None; self.current=r
        while self.tabs.count():
            w=self.tabs.widget(0); self.tabs.removeTab(0); w.deleteLater()
        self.image_picker.blockSignals(True); self.image_picker.clear()
        if not r:
            self.title.setText('No record available for preview'); self.notes.clear(); self.image.show_image(); self.image_picker.blockSignals(False); return
        self.title.setText(r.title); self.notes.setText(r.notes)
        for p in ([r.image] if r.image else [])+r.images: self.image_picker.addItem(p.name,str(p))
        self.image_picker.blockSignals(False); self.change_image()
        if self.stage==0:
            if r.page and r.pdf and r.pdf.is_file():
                try:
                    import fitz
                    with fitz.open(r.pdf) as doc:
                        page=doc[r.page-1]; scale=min(1.6,1100/max(page.rect.width,page.rect.height)); px=page.get_pixmap(matrix=fitz.Matrix(scale,scale),alpha=False); pix=QPixmap(); pix.loadFromData(px.tobytes('png'))
                        if r.bbox and len(r.bbox)==4:
                            rect=fitz.Rect(r.bbox)*page.rotation_matrix; painter=QPainter(pix); painter.setPen(QPen(QColor('#327CC1'),3)); painter.drawRect(int(rect.x0*scale),int(rect.y0*scale),int(rect.width*scale),int(rect.height*scale)); painter.end()
                    pane=ImagePane(); pane.show_image(pix=pix); self.tabs.addTab(pane,f'Source PDF Page {r.page}')
                except Exception as exc: self.add_text('Original Page',f'Failed to preview the original page: {exc}')
            else: self.add_text('Original Page','This earlier run has no verifiable page number, or the original PDF is inaccessible. New runs save the actual page number and region coordinates.')
        if self.stage==1 and r.images:
            self.tabs.addTab(SubfigureGallery(r.images),'Segmented Subfigures')
        if self.stage==3:
            body=QWidget(); bl=QVBoxLayout(body)
            for name,path in r.documents:
                if name in ('Caption','Main Text'):
                    bl.addWidget(QLabel(name)); box=QPlainTextEdit(); box.setReadOnly(True); box.setPlainText(read_text(path)); bl.addWidget(box,1)
            self.tabs.addTab(body,'Caption and Main Text')
        if self.stage==5 and r.html:
            # QTextBrowser provides a lightweight safe local preview; full CSS in external browser.
            body=QWidget(); bl=QVBoxLayout(body); hint=QLabel('Simplified embedded preview. Click below to open the complete HTML layout.'); hint.setWordWrap(True); bl.addWidget(hint); browser=QTextBrowser(); browser.setOpenLinks(False); browser.setOpenExternalLinks(False); browser.setSource(QUrl.fromLocalFile(str(r.html))); bl.addWidget(browser,1); b=QPushButton('Open Full Data Card in Browser'); b.clicked.connect(lambda:open_file(r.html)); bl.addWidget(b); self.tabs.addTab(body,'HTML Data Card')
        for title,path in r.documents:
            data=read_json(path) if path.suffix=='.json' else None
            text=json.dumps(data,ensure_ascii=False,indent=2) if data is not None else read_text(path)
            self.add_text(title,text[:300000]+('\n[Preview truncated]' if len(text)>300000 else ''))
        if not self.tabs.count(): self.add_text('Information','No related text or JSON output is available for this record.')
    def change_image(self,*_): self.image.show_image(self.image_picker.currentData())


class StageMonitor(QWidget):
    """Read the real pipeline status and follow the active step automatically."""
    def __init__(self, root_provider, active_provider, types_provider):
        super().__init__()
        from PySide6.QtWidgets import QCheckBox
        self.root_provider = root_provider
        self.active_provider = active_provider
        self.types_provider = types_provider
        self._scope = None
        self._row_keys = ()
        self._items = {}
        self._processing_keys = ()
        self._follow_target = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel('Document Task'))
        self.paper = QComboBox()
        row.addWidget(self.paper, 1)
        self.auto_follow = QCheckBox('Auto-follow progress')
        self.auto_follow.setChecked(True)
        self.auto_follow.setToolTip('Automatically show the current processing step. Uncheck to browse previous steps.')
        row.addWidget(self.auto_follow)
        button = QPushButton('Refresh Stage Status')
        row.addWidget(button)
        layout.addLayout(row)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(['Step / Spectrum Type', 'Processing Function', 'Status'])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setMinimumHeight(250)
        layout.addWidget(self.tree)
        self.note = QLabel('Status is read from the actual pipeline state file, not inferred from elapsed time.')
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        button.clicked.connect(self.refresh)
        self.paper.currentIndexChanged.connect(self.show_status)
        self.auto_follow.toggled.connect(self._on_follow_toggled)

    def refresh(self):
        refill_papers(self.paper, self.root_provider())
        self.show_status()

    def _on_follow_toggled(self, checked):
        if checked:
            self.show_status(force_follow=True)

    def show_status(self, *_, force_follow=False):
        from PySide6.QtWidgets import QAbstractItemView
        selected = self.paper.currentData()
        if not selected:
            if self._row_keys:
                self.tree.clear()
            self._scope = None
            self._row_keys = ()
            self._items = {}
            self._processing_keys = ()
            self._follow_target = None
            self.note.setText('Status is read from the actual pipeline state file, not inferred from elapsed time.')
            return

        root = Path(selected)
        state = dict_json(root / STATE)
        active = bool(self.active_provider())
        selected_types = tuple(self.types_provider())
        scope = (selected, selected_types)
        scope_changed = scope != self._scope
        rows = [r for r in status_rows(root, active, selected_types)
                if r[0] == 'Shared Pipeline' or r[0] in selected_types]
        keys = tuple((typ, step) for typ, step, status in rows)
        statuses = {(typ, step): status for typ, step, status in rows}
        old_processing = () if scope_changed else self._processing_keys
        old_target = None if scope_changed else self._follow_target
        processing = tuple(key for key in keys if statuses[key] == 'Processing') if active else ()

        # Follow the newly active step. If more than one is active, stay on
        # the previous target until a new processing step is detected.
        newly_active = [key for key in processing if key not in old_processing]
        if newly_active:
            target = newly_active[0]
        elif old_target in processing:
            target = old_target
        elif processing:
            target = processing[0]
        elif old_target is not None and statuses.get(old_target) == 'Failed':
            # Keep an actual failed step in view when processing stops there.
            target = old_target
        else:
            target = None

        structure_changed = scope_changed or keys != self._row_keys
        scrollbar = self.tree.verticalScrollBar()
        old_scroll = scrollbar.value()
        if structure_changed:
            self.tree.clear()
            self._items = {}
            for typ, step, status in rows:
                item = QTreeWidgetItem([f'{typ} · Step {step}', STEPS[step - 1], status])
                self.tree.addTopLevelItem(item)
                self._items[(typ, step)] = item
        # Ordinary refreshes update rows in place: no clearing the table or
        # resetting the user's scrollbar every three seconds.
        colors = {'Completed': '#268675', 'Processing': '#2462A4', 'Failed': '#B34545'}
        for key, status in statuses.items():
            item = self._items[key]
            if item.text(2) != status:
                item.setText(2, status)
            item.setForeground(2, QColor(colors.get(status, '#64748B')))

        self._scope = scope
        self._row_keys = keys
        self._processing_keys = processing
        self._follow_target = target
        if structure_changed:
            self.tree.doItemsLayout()
            scrollbar.setValue(0 if scope_changed else old_scroll)
        # Move only on a real step change, a new task, or re-enabling follow.
        # While a step is unchanged, manual scrolling is left undisturbed.
        if (self.auto_follow.isChecked() and target is not None
                and (force_follow or target != old_target or structure_changed)):
            self.tree.doItemsLayout()
            self.tree.scrollToItem(self._items[target], QAbstractItemView.ScrollHint.PositionAtCenter)

        self.note.setText('Shared pipeline status: ' + str(state.get('status', 'Not recorded'))
                          + '. Steps 6–9 are shown for selected spectrum types only.')
