// Application State
export const state = {
    clusteredGroups: {},
    activeGroup: null,
    sourceDir: "",
    exportDir: "",
    sensitivity: 0.58,
    workers: 4,
    clusteringMethod: "agglomerative",
    minSharpness: 120,
    flipTta: false,
    detSize: 1280,
    targetPeople: null,
    groupUnidentified: true,
    isScanning: false,
    scanPaused: false,
    pausedAt: null,
    pausedDurationMs: 0,
    scanToken: 0,
    pollTimerId: null,
    scanStartTime: null,
    activeFaceData: null,
    wizardActive: false,
    wizardIndex: 0,
    wizardGroups: [],
    wizardDirty: false,
    learnActive: false,
    learnFromScan: false,
    learnQueue: [],
    learnIndex: 0,
    learnHistory: [],
    activeFilter: "all", // "all", "warnings"
    sortByOption: "size_desc", // "size_desc", "size_asc", "name_asc", "warnings_desc"
    trayFaces: [],
    contextMenuFace: null,
    selectedFaceIds: [],
    confettiRafId: null,
    lastFocusedElement: null,
};

// Cached DOM Elements
export const elements = {
    sourceDirInput: document.getElementById('source-dir'),
    exportDirInput: document.getElementById('export-dir'),
    btnScan: document.getElementById('btn-scan'),
    btnClearCache: document.getElementById('btn-clear-cache'),
    cacheSizeHint: document.getElementById('cache-size-hint'),
    btnExport: document.getElementById('btn-export'),
    btnCreateSamples: document.getElementById('btn-create-samples'),
    sensitivitySlider: document.getElementById('sensitivity-slider'),
    sensitivityValue: document.getElementById('sensitivity-value'),
    btnAutoTune: document.getElementById('btn-auto-tune'),
    targetPeopleInput: document.getElementById('target-people-input'),
    btnApplyTarget: document.getElementById('btn-apply-target'),
    groupUnidentifiedCheckbox: document.getElementById('group-unidentified-checkbox'),
    btnAssignUnidentified: document.getElementById('btn-assign-unidentified'),
    configClustering: document.getElementById('config-clustering'),
    configExport: document.getElementById('config-export'),
    configNaming: document.getElementById('config-naming'),
    btnWizard: document.getElementById('btn-wizard'),
    btnLearn: document.getElementById('btn-learn'),
    learnStatsHint: document.getElementById('learn-stats-hint'),
    learnModal: document.getElementById('learn-modal'),
    learnCloseBtn: document.getElementById('learn-close-btn'),
    learnProgressText: document.getElementById('learn-progress-text'),
    learnProgressBar: document.getElementById('learn-progress-bar'),
    learnSimilarityText: document.getElementById('learn-similarity-text'),
    learnAvatarA: document.getElementById('learn-avatar-a'),
    learnAvatarB: document.getElementById('learn-avatar-b'),
    learnNameA: document.getElementById('learn-name-a'),
    learnNameB: document.getElementById('learn-name-b'),
    learnCountA: document.getElementById('learn-count-a'),
    learnCountB: document.getElementById('learn-count-b'),
    learnBtnSame: document.getElementById('learn-btn-same'),
    learnBtnDifferent: document.getElementById('learn-btn-different'),
    learnBtnSkip: document.getElementById('learn-btn-skip'),
    learnBtnPrev: document.getElementById('learn-btn-prev'),
    btnClearLearn: document.getElementById('btn-clear-learn'),
    exportThresholdSlider: document.getElementById('export-threshold-slider'),
    exportThresholdValue: document.getElementById('export-threshold-value'),
    exportExcludeCheckbox: document.getElementById('export-exclude-checkbox'),
    btnChooseSourceDir: document.getElementById('btn-choose-source'),
    btnChooseExportDir: document.getElementById('btn-choose-export'),
    exportStructureSelect: document.getElementById('export-structure'),
    workersSlider: document.getElementById('workers-slider'),
    workersValue: document.getElementById('workers-value'),
    sensitivityExplain: document.getElementById('sensitivity-explain'),
    visNode1: document.getElementById('vis-node-1'),
    visNode2: document.getElementById('vis-node-2'),
    visNode3: document.getElementById('vis-node-3'),
    visNode4: document.getElementById('vis-node-4'),
    structurePreview: document.getElementById('structure-preview'),
    filterAll: document.getElementById('filter-all'),
    filterWarnings: document.getElementById('filter-warnings'),
    sortBy: document.getElementById('sort-by'),

    appStatusBadge: document.getElementById('app-status-badge'),
    appStatusText: document.getElementById('app-status-text'),
    statTotalPhotos: document.getElementById('stat-total-photos'),
    statTotalFaces: document.getElementById('stat-total-faces'),
    statTotalPeople: document.getElementById('stat-total-people'),

    emptyState: document.getElementById('empty-state'),
    scanProgressPanel: document.getElementById('scan-progress-panel'),
    resultsGridPanel: document.getElementById('results-grid-panel'),
    peopleGrid: document.getElementById('people-grid'),

    progressTitle: document.getElementById('progress-title'),
    progressFile: document.getElementById('progress-file'),
    progressBarFill: document.getElementById('progress-bar-fill'),
    progressCount: document.getElementById('progress-count'),
    progressFaces: document.getElementById('progress-faces'),
    btnPauseScan: document.getElementById('btn-pause-scan'),
    btnPauseText: document.getElementById('btn-pause-text'),
    btnStopScan: document.getElementById('btn-stop-scan'),

    groupModal: document.getElementById('group-modal'),
    modalCloseBtn: document.getElementById('modal-close-btn'),
    modalAvatar: document.getElementById('modal-avatar'),
    modalPersonName: document.getElementById('modal-person-name'),
    modalPhotosCount: document.getElementById('modal-photos-count'),
    modalFacesGallery: document.getElementById('modal-faces-gallery'),

    wizardModal: document.getElementById('wizard-modal'),
    wizardCloseBtn: document.getElementById('wizard-close-btn'),
    wizardAvatar: document.getElementById('wizard-avatar'),
    wizardNameInput: document.getElementById('wizard-name-input'),
    wizardFacesGallery: document.getElementById('wizard-faces-gallery'),
    wizardProgressText: document.getElementById('wizard-progress-text'),
    wizardProgressBar: document.getElementById('wizard-progress-bar'),
    wizardBtnPrev: document.getElementById('wizard-btn-prev'),
    wizardBtnSkip: document.getElementById('wizard-btn-skip'),
    wizardBtnNext: document.getElementById('wizard-btn-next'),

    imageLightbox: document.getElementById('image-lightbox'),
    lightboxCloseBtn: document.getElementById('lightbox-close-btn'),
    lightboxImage: document.getElementById('lightbox-image'),
    lightboxBbox: document.getElementById('lightbox-bbox'),
    lightboxPhotoName: document.getElementById('lightbox-photo-name'),
    lightboxPhotoPath: document.getElementById('lightbox-photo-path'),

    appDialog: document.getElementById('app-dialog'),
    appDialogBackdrop: document.getElementById('app-dialog-backdrop'),
    appDialogTitle: document.getElementById('app-dialog-title'),
    appDialogMessage: document.getElementById('app-dialog-message'),
    appDialogInput: document.getElementById('app-dialog-input'),
    appDialogCancel: document.getElementById('app-dialog-cancel'),
    appDialogConfirm: document.getElementById('app-dialog-confirm'),

    sortTray: document.getElementById('sort-tray'),
    trayCountBadge: document.getElementById('tray-count-badge'),
    btnTrayCreateGroup: document.getElementById('btn-tray-create-group'),
    btnTrayClear: document.getElementById('btn-tray-clear'),
    btnTrayToggle: document.getElementById('btn-tray-toggle'),
    trayEmptyState: document.getElementById('tray-empty-state'),
    trayFacesList: document.getElementById('tray-faces-list'),

    faceContextMenu: document.getElementById('face-context-menu'),
    menuAddToTray: document.getElementById('menu-add-to-tray'),
    menuCreateGroup: document.getElementById('menu-create-group'),
    menuViewOriginal: document.getElementById('menu-view-original'),

    confettiCanvas: document.getElementById('confetti-canvas'),
    toastContainer: document.getElementById('toast-container'),

    detModelSelect: document.getElementById('det-model-select'),
    recModelSelect: document.getElementById('rec-model-select'),
    detSizeSelect: document.getElementById('det-size-select'),
    flipTtaCheckbox: document.getElementById('flip-tta-checkbox'),
    gpuRecommendHint: document.getElementById('gpu-recommend-hint'),
    sharpnessSlider: document.getElementById('sharpness-slider'),
    sharpnessValue: document.getElementById('sharpness-value'),
    clusterMethodSelect: document.getElementById('cluster-method-select'),
    historyPanel: document.getElementById('history-panel'),
    historyTimelineList: document.getElementById('history-timeline-list'),
    btnClearHistory: document.getElementById('btn-clear-history'),
    navBtnDashboard: document.getElementById('nav-btn-dashboard'),
    navBtnHistory: document.getElementById('nav-btn-history'),

    historyTabScans: document.getElementById('history-tab-scans'),
    historyTabOthers: document.getElementById('history-tab-others'),
    historyScansPanel: document.getElementById('history-scans-panel'),
    historyOthersPanel: document.getElementById('history-others-panel'),
    historyScansTbody: document.getElementById('history-scans-tbody'),
    historyScansEmpty: document.getElementById('history-scans-empty'),
    historyOthersEmpty: document.getElementById('history-others-empty'),
    metricTotalBatches: document.getElementById('metric-total-batches'),
    metricTotalDetectedFaces: document.getElementById('metric-total-detected-faces'),
    metricAvgProcessTime: document.getElementById('metric-avg-process-time'),
};

const STORAGE_SOURCE_KEY = 'face_sorter_source_dir';
const STORAGE_EXPORT_KEY = 'face_sorter_export_dir';

export function loadSavedDirs() {
    try {
        const savedSource = localStorage.getItem(STORAGE_SOURCE_KEY);
        const savedExport = localStorage.getItem(STORAGE_EXPORT_KEY);
        if (savedSource && elements.sourceDirInput && !elements.sourceDirInput.value) {
            elements.sourceDirInput.value = savedSource;
        }
        if (savedExport && elements.exportDirInput && !elements.exportDirInput.value) {
            elements.exportDirInput.value = savedExport;
        }
    } catch {
        // Ignore storage restrictions
    }
}

export function saveDirs(sourceDir, exportDir) {
    try {
        if (sourceDir !== undefined && sourceDir !== null) {
            localStorage.setItem(STORAGE_SOURCE_KEY, sourceDir);
        }
        if (exportDir !== undefined && exportDir !== null) {
            localStorage.setItem(STORAGE_EXPORT_KEY, exportDir);
        }
    } catch {
        // Ignore storage restrictions
    }
}
