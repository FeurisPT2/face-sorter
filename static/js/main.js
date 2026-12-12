import { state, elements, loadSavedDirs, saveDirs } from './state.js';
import {
    apiFetch,
    isDialogOpen,
    setActiveTab,
    showToast,
    trapModalFocus,
} from './utils.js';
import {
    debouncedCluster,
    fetchClusters,
    renderPeopleGrid,
    triggerAssignUnidentified,
    triggerAutoTune,
    updateSensitivityVisualizer,
    updateStructureVisualizer,
} from './grid.js';
import {
    alignLightboxBbox,
    clearSelection,
    closeLightbox,
    closeModal,
    createGroupFromSingleFace,
    hideFaceContextMenu,
    openLightbox,
    savePersonName,
} from './modal.js';
import { addFaceToTray, clearTray, createGroupFromTray, updateTrayUI } from './tray.js';
import { closeWizard, prevWizard, saveAndNextWizard, skipWizard, startNamingWizard } from './wizard.js';
import {
    clearAllLearnData,
    closeLearnModal,
    learnGoBack,
    refreshLearnStatsHint,
    startLearningQuiz,
    submitLearnFeedback,
} from './learn.js';
import { clearHistory, fetchAndRenderHistory } from './history.js';
import {
    chooseDirectory,
    clearFaceCache,
    createSamplePhotos,
    exportResults,
    refreshCacheSizeHint,
    requestStopScan,
    startScanning,
    togglePauseScan,
} from './scan.js';

function switchToDashboard() {
    setActiveTab(elements.navBtnDashboard, [elements.navBtnHistory]);
    elements.historyPanel.classList.add('hidden');

    if (state.isScanning) {
        elements.scanProgressPanel.classList.remove('hidden');
        elements.resultsGridPanel.classList.add('hidden');
        elements.emptyState.classList.add('hidden');
    } else if (state.clusteredGroups && Object.keys(state.clusteredGroups).length > 0) {
        elements.scanProgressPanel.classList.add('hidden');
        elements.resultsGridPanel.classList.remove('hidden');
        elements.emptyState.classList.add('hidden');
    } else {
        elements.scanProgressPanel.classList.add('hidden');
        elements.resultsGridPanel.classList.add('hidden');
        elements.emptyState.classList.remove('hidden');
    }
}

function handleRescanFromHistory(dirPath) {
    elements.sourceDirInput.value = dirPath;
    saveDirs(dirPath, elements.exportDirInput?.value.trim());
    switchToDashboard();
    showToast(`Đã chọn lại thư mục: ${dirPath}`, 'info');
    startScanning();
}

function setupGlobalKeyboardHandler() {
    document.addEventListener('keydown', (e) => {
        // 1. Custom dialog has top priority
        if (isDialogOpen()) {
            return;
        }

        // 2. Lightbox on top of everything else
        if (!elements.imageLightbox.classList.contains('hidden')) {
            if (e.key === 'Escape') {
                e.preventDefault();
                closeLightbox();
            } else if (e.key === 'Tab') {
                trapModalFocus(elements.imageLightbox, e);
            }
            return;
        }

        // 3. AI Learning modal
        if (state.learnActive && !elements.learnModal.classList.contains('hidden')) {
            if (e.key === 'Tab') {
                trapModalFocus(elements.learnModal, e);
                return;
            }
            const tag = document.activeElement?.tagName;
            if (tag === 'INPUT' || tag === 'TEXTAREA') return;

            if (e.key === 'ArrowLeft') {
                e.preventDefault();
                learnGoBack();
            } else if (e.key === 'y' || e.key === 'Y') {
                submitLearnFeedback(true);
            } else if (e.key === 'n' || e.key === 'N') {
                submitLearnFeedback(false);
            } else if (e.key === 's' || e.key === 'S') {
                submitLearnFeedback(null, true);
            } else if (e.key === 'Escape') {
                e.preventDefault();
                closeLearnModal();
            }
            return;
        }

        // 4. Naming Wizard modal
        if (state.wizardActive && !elements.wizardModal.classList.contains('hidden')) {
            if (e.key === 'Escape') {
                e.preventDefault();
                closeWizard();
            } else if (e.key === 'Tab') {
                trapModalFocus(elements.wizardModal, e);
            }
            return;
        }

        // 5. Group Details modal
        if (!elements.groupModal.classList.contains('hidden')) {
            if (e.key === 'Escape') {
                e.preventDefault();
                closeModal();
            } else if (e.key === 'Tab') {
                trapModalFocus(elements.groupModal, e);
            }
        }
    });
}

function initEvents() {
    loadSavedDirs();

    elements.sourceDirInput?.addEventListener('change', () => {
        saveDirs(elements.sourceDirInput.value.trim(), elements.exportDirInput?.value.trim());
    });
    elements.exportDirInput?.addEventListener('change', () => {
        saveDirs(elements.sourceDirInput?.value.trim(), elements.exportDirInput.value.trim());
    });

    elements.btnScan.addEventListener('click', startScanning);
    elements.btnExport.addEventListener('click', exportResults);

    // Sorting Tray
    if (elements.btnTrayToggle) {
        elements.btnTrayToggle.addEventListener('click', (e) => {
            e.stopPropagation();
            elements.sortTray.classList.toggle('collapsed');
        });
        elements.sortTray.querySelector('.tray-header').addEventListener('click', (e) => {
            if (!e.target.closest('.tray-header-actions')) {
                elements.sortTray.classList.toggle('collapsed');
            }
        });
    }

    elements.btnTrayClear?.addEventListener('click', clearTray);
    elements.btnTrayCreateGroup?.addEventListener('click', createGroupFromTray);

    if (elements.sortTray) {
        elements.sortTray.addEventListener('dragover', (e) => {
            e.preventDefault();
            elements.sortTray.classList.add('drag-over');
        });

        elements.sortTray.addEventListener('dragleave', () => {
            elements.sortTray.classList.remove('drag-over');
        });

        elements.sortTray.addEventListener('drop', (e) => {
            e.preventDefault();
            elements.sortTray.classList.remove('drag-over');

            const rawData = e.dataTransfer.getData('text/plain');
            const isFromTray = e.dataTransfer.getData('source/tray') === 'true';
            const isMultiple = e.dataTransfer.getData('is_multiple') === 'true';

            if (!rawData || isFromTray) return;

            const findFaceById = (id) => {
                if (state.activeGroup) {
                    const hit = state.activeGroup.faces.find((f) => f.id === id);
                    if (hit) return hit;
                }
                for (const group of Object.values(state.clusteredGroups)) {
                    const hit = group.faces.find((f) => f.id === id);
                    if (hit) return hit;
                }
                return null;
            };

            if (isMultiple) {
                try {
                    const faceIds = JSON.parse(rawData);
                    if (Array.isArray(faceIds)) {
                        let addedCount = 0;
                        faceIds.forEach((fid) => {
                            const faceObj = findFaceById(fid);
                            if (faceObj && addFaceToTray(faceObj, true)) {
                                addedCount += 1;
                            }
                        });
                        if (addedCount > 0) {
                            elements.sortTray.classList.remove('collapsed');
                            showToast(`Đã thêm ${addedCount} khuôn mặt vào khay sắp xếp.`, 'success');
                        }
                        clearSelection();
                    }
                } catch (err) {
                    console.error('Lỗi parse JSON khi kéo nhiều ảnh vào khay:', err);
                }
            } else {
                const faceObj = findFaceById(rawData);
                if (faceObj) {
                    addFaceToTray(faceObj);
                    elements.sortTray.classList.remove('collapsed');
                }
            }
        });
    }

    // Context Menu
    if (elements.faceContextMenu) {
        document.addEventListener('click', hideFaceContextMenu);
        window.addEventListener('resize', hideFaceContextMenu);
        elements.modalFacesGallery?.addEventListener('scroll', hideFaceContextMenu);

        elements.menuAddToTray.addEventListener('click', () => {
            if (!state.contextMenuFace) return;
            if (state.selectedFaceIds && state.selectedFaceIds.includes(state.contextMenuFace.id)) {
                let addedCount = 0;
                state.selectedFaceIds.forEach((id) => {
                    const faceObj = state.activeGroup?.faces.find((f) => f.id === id);
                    if (faceObj && !state.trayFaces.some((tf) => tf.id === id)) {
                        state.trayFaces.push(faceObj);
                        addedCount += 1;
                    }
                });
                updateTrayUI();
                if (addedCount > 0) {
                    showToast(`Đã thêm ${addedCount} khuôn mặt đã chọn vào khay.`, 'success');
                }
                clearSelection();
            } else {
                addFaceToTray(state.contextMenuFace);
            }
        });

        elements.menuCreateGroup.addEventListener('click', createGroupFromSingleFace);
        elements.menuViewOriginal.addEventListener('click', () => {
            if (state.contextMenuFace) {
                openLightbox(state.contextMenuFace);
            }
        });
    }

    elements.btnPauseScan?.addEventListener('click', togglePauseScan);
    elements.btnStopScan?.addEventListener('click', requestStopScan);

    elements.sensitivitySlider.addEventListener('input', (e) => {
        const val = parseFloat(e.target.value);
        state.sensitivity = val;
        elements.sensitivityValue.textContent = val.toFixed(2);
        updateSensitivityVisualizer(val);
        debouncedCluster(val);
    });

    // Modals & Lightbox
    elements.modalCloseBtn.addEventListener('click', closeModal);
    elements.groupModal.querySelector('.modal-backdrop').addEventListener('click', closeModal);

    elements.lightboxCloseBtn.addEventListener('click', closeLightbox);
    elements.imageLightbox.querySelector('.lightbox-backdrop').addEventListener('click', closeLightbox);

    elements.modalPersonName.addEventListener('blur', savePersonName);
    elements.modalPersonName.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
            e.target.blur();
        }
    });

    // Wizard
    elements.wizardCloseBtn.addEventListener('click', closeWizard);
    elements.wizardModal.querySelector('.modal-backdrop').addEventListener('click', closeWizard);
    elements.wizardBtnPrev.addEventListener('click', prevWizard);
    elements.wizardBtnSkip.addEventListener('click', skipWizard);
    elements.wizardBtnNext.addEventListener('click', saveAndNextWizard);
    elements.wizardNameInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
            saveAndNextWizard();
        }
    });
    elements.btnWizard.addEventListener('click', startNamingWizard);

    // AI Learning
    elements.btnLearn?.addEventListener('click', () => startLearningQuiz(false));
    if (elements.learnCloseBtn) {
        elements.learnCloseBtn.addEventListener('click', closeLearnModal);
        elements.learnModal.querySelector('.modal-backdrop').addEventListener('click', closeLearnModal);
    }
    elements.learnBtnSame?.addEventListener('click', () => submitLearnFeedback(true));
    elements.learnBtnDifferent?.addEventListener('click', () => submitLearnFeedback(false));
    elements.learnBtnSkip?.addEventListener('click', () => submitLearnFeedback(null, true));
    elements.learnBtnPrev?.addEventListener('click', learnGoBack);
    elements.btnClearLearn?.addEventListener('click', clearAllLearnData);

    if (elements.learnAvatarA) {
        elements.learnAvatarA.addEventListener('click', () => {
            const item = state.learnQueue[state.learnIndex];
            if (item && item.face_a) openLightbox(item.face_a);
        });
        elements.learnAvatarA.style.cursor = 'pointer';
        elements.learnAvatarA.title = 'Click để xem ảnh gốc';
    }
    if (elements.learnAvatarB) {
        elements.learnAvatarB.addEventListener('click', () => {
            const item = state.learnQueue[state.learnIndex];
            if (item && item.face_b) openLightbox(item.face_b);
        });
        elements.learnAvatarB.style.cursor = 'pointer';
        elements.learnAvatarB.title = 'Click để xem ảnh gốc';
    }

    setupGlobalKeyboardHandler();
    refreshLearnStatsHint();

    elements.btnClearCache?.addEventListener('click', clearFaceCache);
    refreshCacheSizeHint();

    elements.lightboxImage.addEventListener('load', alignLightboxBbox);
    window.addEventListener('resize', alignLightboxBbox);

    elements.btnCreateSamples.addEventListener('click', createSamplePhotos);

    elements.exportThresholdSlider?.addEventListener('input', (e) => {
        elements.exportThresholdValue.textContent = `${e.target.value} mặt`;
    });

    elements.btnChooseSourceDir?.addEventListener('click', () =>
        chooseDirectory(elements.sourceDirInput)
    );
    elements.btnChooseExportDir?.addEventListener('click', () =>
        chooseDirectory(elements.exportDirInput)
    );

    elements.exportStructureSelect?.addEventListener('change', (e) => {
        updateStructureVisualizer(e.target.value);
    });

    elements.workersSlider?.addEventListener('input', (e) => {
        const val = parseInt(e.target.value, 10);
        state.workers = val;
        elements.workersValue.textContent = val;
    });

    elements.sharpnessSlider?.addEventListener('input', (e) => {
        const val = parseInt(e.target.value, 10);
        state.minSharpness = val;
        if (elements.sharpnessValue) {
            elements.sharpnessValue.textContent = val;
        }
    });

    elements.clusterMethodSelect?.addEventListener('change', (e) => {
        state.clusteringMethod = e.target.value;
        if (state.clusteredGroups && Object.keys(state.clusteredGroups).length > 0) {
            fetchClusters(state.sensitivity);
        }
    });

    elements.detSizeSelect?.addEventListener('change', (e) => {
        const val = parseInt(e.target.value, 10);
        if (Number.isFinite(val)) {
            state.detSize = val;
        }
    });

    elements.flipTtaCheckbox?.addEventListener('change', (e) => {
        state.flipTta = Boolean(e.target.checked);
    });

    elements.btnAutoTune?.addEventListener('click', triggerAutoTune);
    elements.btnAssignUnidentified?.addEventListener('click', triggerAssignUnidentified);

    const parseTargetPeopleInput = () => {
        const raw = elements.targetPeopleInput?.value.trim() || '';
        if (!raw) return null;
        const parsed = parseInt(raw, 10);
        if (!Number.isFinite(parsed) || parsed < 1) return null;
        return Math.min(2000, parsed);
    };

    const applyTargetPeople = () => {
        const val = parseTargetPeopleInput();
        state.targetPeople = val;
        if (elements.targetPeopleInput) {
            elements.targetPeopleInput.value = val !== null ? String(val) : '';
        }
        if (state.clusteredGroups && Object.keys(state.clusteredGroups).length > 0) {
            triggerAutoTune();
        }
    };

    elements.btnApplyTarget?.addEventListener('click', applyTargetPeople);
    elements.targetPeopleInput?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
            e.preventDefault();
            applyTargetPeople();
        }
    });
    elements.targetPeopleInput?.addEventListener('change', () => {
        const val = parseTargetPeopleInput();
        state.targetPeople = val;
        if (val === null && state.clusteredGroups && Object.keys(state.clusteredGroups).length > 0) {
            fetchClusters(state.sensitivity);
        }
    });

    if (elements.groupUnidentifiedCheckbox) {
        state.groupUnidentified = Boolean(elements.groupUnidentifiedCheckbox.checked);
        elements.groupUnidentifiedCheckbox.addEventListener('change', (e) => {
            state.groupUnidentified = Boolean(e.target.checked);
            if (state.clusteredGroups && Object.keys(state.clusteredGroups).length > 0) {
                fetchClusters(state.sensitivity);
            }
        });
    }

    if (elements.filterAll && elements.filterWarnings) {
        elements.filterAll.addEventListener('click', () => {
            setActiveTab(elements.filterAll, [elements.filterWarnings]);
            state.activeFilter = 'all';
            renderPeopleGrid();
        });

        elements.filterWarnings.addEventListener('click', () => {
            setActiveTab(elements.filterWarnings, [elements.filterAll]);
            state.activeFilter = 'warnings';
            renderPeopleGrid();
        });
    }

    elements.sortBy?.addEventListener('change', (e) => {
        state.sortByOption = e.target.value;
        renderPeopleGrid();
    });

    updateSensitivityVisualizer(parseFloat(elements.sensitivitySlider.value));
    updateStructureVisualizer(elements.exportStructureSelect.value);

    apiFetch('/api/system-info')
        .then((info) => {
            if (elements.workersSlider) {
                const cpuCount = info.cpu_count;
                elements.workersSlider.max = cpuCount;

                const hint = elements.workersSlider.nextElementSibling;
                if (hint && hint.classList.contains('slider-hint')) {
                    const deviceLabel = info.device_label || 'CPU';
                    if (info.is_gpu) {
                        hint.textContent = `Thiết bị AI: ${deviceLabel} — dùng 1 đến ${cpuCount} luồng đọc ảnh song song để nuôi GPU.`;
                    } else {
                        hint.textContent = `Thiết bị AI: ${deviceLabel} — hỗ trợ từ 1 đến ${cpuCount} luồng xử lý song song.`;
                    }
                }

                const defaultVal = info.is_gpu
                    ? Math.min(12, Math.max(6, cpuCount - 2), cpuCount)
                    : Math.min(Math.max(4, Math.floor(cpuCount / 2)), cpuCount);
                elements.workersSlider.value = defaultVal;
                state.workers = defaultVal;
                if (elements.workersValue) {
                    elements.workersValue.textContent = defaultVal;
                }
            }

            if (info.is_gpu) {
                if (elements.flipTtaCheckbox) {
                    elements.flipTtaCheckbox.checked = true;
                    state.flipTta = true;
                }
                if (elements.gpuRecommendHint) {
                    elements.gpuRecommendHint.textContent =
                        `Đã phát hiện ${info.device_label}: Đã bật Flip TTA. Khuyên dùng SCRFD 10G + Ensemble GlintR100+R50 + 1600px + Flip TTA + k-Reciprocal Re-ranking để chính xác tối đa.`;
                }
            } else if (elements.gpuRecommendHint) {
                elements.gpuRecommendHint.textContent =
                    'Đang chạy CPU: giữ 1280px và tắt Flip TTA để quét nhanh hơn.';
            }
        })
        .catch((err) => console.log('System info fetch error:', err));

    // Main Dashboard / History navigation
    if (elements.navBtnDashboard && elements.navBtnHistory) {
        elements.navBtnDashboard.addEventListener('click', switchToDashboard);

        elements.navBtnHistory.addEventListener('click', () => {
            setActiveTab(elements.navBtnHistory, [elements.navBtnDashboard]);
            elements.scanProgressPanel.classList.add('hidden');
            elements.resultsGridPanel.classList.add('hidden');
            elements.emptyState.classList.add('hidden');
            elements.historyPanel.classList.remove('hidden');

            if (elements.historyTabScans && elements.historyTabOthers) {
                setActiveTab(elements.historyTabScans, [elements.historyTabOthers]);
                elements.historyScansPanel.classList.remove('hidden');
                elements.historyOthersPanel.classList.add('hidden');
            }

            fetchAndRenderHistory(handleRescanFromHistory);
        });
    }

    if (elements.historyTabScans && elements.historyTabOthers) {
        elements.historyTabScans.addEventListener('click', () => {
            setActiveTab(elements.historyTabScans, [elements.historyTabOthers]);
            elements.historyScansPanel.classList.remove('hidden');
            elements.historyOthersPanel.classList.add('hidden');
        });

        elements.historyTabOthers.addEventListener('click', () => {
            setActiveTab(elements.historyTabOthers, [elements.historyTabScans]);
            elements.historyOthersPanel.classList.remove('hidden');
            elements.historyScansPanel.classList.add('hidden');
        });
    }

    elements.btnClearHistory?.addEventListener('click', () => clearHistory(handleRescanFromHistory));

    updateTrayUI();
}

document.addEventListener('DOMContentLoaded', () => {
    initEvents();
});
