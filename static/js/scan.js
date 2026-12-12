import { state, elements, saveDirs } from './state.js';
import { apiFetch, showConfirm, showToast, triggerConfetti } from './utils.js';
import { fetchClusters, renderPeopleGrid, updateSensitivityVisualizer } from './grid.js';
import { openGroupDetails } from './modal.js';
import { promptLearningAfterScan } from './learn.js';

function stopPolling() {
    if (state.pollTimerId !== null) {
        clearTimeout(state.pollTimerId);
        state.pollTimerId = null;
    }
}

function scheduleStatusPoll(token) {
    stopPolling();
    state.pollTimerId = setTimeout(() => pollScanStatus(token), 500);
}

export function startScanning() {
    const srcDir = elements.sourceDirInput.value.trim();
    if (!srcDir) {
        showToast('Vui lòng nhập đường dẫn thư mục ảnh gốc.', 'error');
        return;
    }

    saveDirs(srcDir, elements.exportDirInput?.value.trim());

    stopPolling();
    state.scanToken += 1;
    const myToken = state.scanToken;

    state.sourceDir = srcDir;
    state.isScanning = true;
    state.scanPaused = false;
    state.pausedAt = null;
    state.pausedDurationMs = 0;
    state.scanStartTime = Date.now();

    resetPauseButtonMarkup();
    elements.btnScan.disabled = true;
    elements.historyPanel.classList.add('hidden');
    elements.emptyState.classList.add('hidden');
    elements.resultsGridPanel.classList.add('hidden');
    elements.scanProgressPanel.classList.remove('hidden');

    elements.appStatusBadge.className = 'status-badge scanning';
    elements.appStatusText.textContent = 'Đang quét ảnh...';

    const workersCount = elements.workersSlider ? parseInt(elements.workersSlider.value, 10) : 4;
    const detModel = elements.detModelSelect ? elements.detModelSelect.value : 'scrfd';
    const recModel = elements.recModelSelect ? elements.recModelSelect.value : 'arcface_r50';
    const clusteringMethod = elements.clusterMethodSelect
        ? elements.clusterMethodSelect.value
        : state.clusteringMethod;
    const minSharpness = elements.sharpnessSlider
        ? parseFloat(elements.sharpnessSlider.value)
        : state.minSharpness;
    const detSize = elements.detSizeSelect
        ? parseInt(elements.detSizeSelect.value, 10)
        : state.detSize;
    const flipTta = elements.flipTtaCheckbox
        ? Boolean(elements.flipTtaCheckbox.checked)
        : Boolean(state.flipTta);

    apiFetch('/api/scan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            source_dir: srcDir,
            workers: workersCount,
            detection_model: detModel,
            recognition_model: recModel,
            clustering_method: clusteringMethod,
            min_sharpness: minSharpness,
            det_size: detSize,
            flip_tta: flipTta,
        }),
    })
        .then(() => {
            if (myToken !== state.scanToken) return;
            showToast('Bắt đầu tiến trình phân tích ảnh kỷ yếu...', 'info');
            scheduleStatusPoll(myToken);
        })
        .catch((err) => {
            if (myToken !== state.scanToken) return;
            showToast(err.message || 'Không thể quét thư mục.', 'error');
            resetToIdle();
        });
}

async function pollScanStatus(token) {
    if (token !== state.scanToken) return;

    try {
        const status = await apiFetch('/api/scan-status');
        if (token !== state.scanToken) return;

        if (status.status === 'scanning' || status.status === 'paused') {
            const total = status.total_files || 0;
            const processed = status.processed_files || 0;
            const pct = total > 0 ? (processed / total) * 100 : 0;

            let speedText = '';
            if (processed > 0 && state.scanStartTime && status.status === 'scanning') {
                const activeElapsedMs = Date.now() - state.scanStartTime - state.pausedDurationMs;
                const elapsedSec = activeElapsedMs / 1000;
                if (elapsedSec > 0.1) {
                    const rate = processed / elapsedSec;
                    const speed = rate.toFixed(1);
                    const remaining = Math.max(0, total - processed);
                    const etaSec = remaining / rate;
                    const etaMin = Math.floor(etaSec / 60);
                    const etaSecRem = Math.floor(etaSec % 60);
                    speedText = ` • ${speed} ảnh/giây • ETA: ${etaMin}p${etaSecRem < 10 ? '0' : ''}${etaSecRem}s`;
                }
            } else if (status.status === 'paused') {
                speedText = ' • Đang tạm dừng';
            }

            elements.progressTitle.textContent =
                status.status === 'paused'
                    ? 'Đang tạm dừng...'
                    : total > 0
                      ? `Đang xử lý ảnh (${Math.round(pct)}%)`
                      : 'Đang phân tích thư mục...';
            elements.progressFile.textContent = status.current_file || '...';
            elements.progressBarFill.style.width = `${pct}%`;
            elements.progressCount.textContent = `Đã xử lý: ${processed}/${total} ảnh${speedText}`;
            elements.progressFaces.textContent = `Đã tìm thấy: ${status.faces_found} khuôn mặt`;

            elements.statTotalPhotos.textContent = total;
            elements.statTotalFaces.textContent = status.faces_found;

            updatePauseUI(status.status === 'paused');
            scheduleStatusPoll(token);
        } else if (status.status === 'done') {
            stopPolling();
            state.isScanning = false;
            state.scanPaused = false;
            resetPauseButtonMarkup();

            elements.statTotalPhotos.textContent = status.total_files || 0;
            elements.statTotalFaces.textContent = status.faces_found || 0;

            showToast(
                `Hoàn tất! Đã xử lý toàn bộ ảnh và tìm thấy ${status.faces_found} khuôn mặt.`,
                'success'
            );

            elements.configNaming.classList.remove('disabled-before-scan');
            elements.configClustering.classList.remove('disabled-before-scan');
            elements.configExport.classList.remove('disabled-before-scan');

            elements.btnScan.disabled = false;
            elements.scanProgressPanel.classList.add('hidden');

            elements.appStatusBadge.className = 'status-badge done';
            elements.appStatusText.textContent = 'Hoàn thành phân loại';

            if (status.optimal_sensitivity != null) {
                const tuned = Number(status.optimal_sensitivity);
                state.sensitivity = tuned;
                elements.sensitivitySlider.value = tuned;
                elements.sensitivityValue.textContent = tuned.toFixed(2);
                updateSensitivityVisualizer(tuned);
                showToast(`Đã tự tối ưu độ nhạy: ${tuned.toFixed(2)}`, 'info');
            }

            fetchClusters(state.sensitivity, false).then(() => {
                refreshCacheSizeHint();
                promptLearningAfterScan();
            });
        } else if (status.status === 'idle') {
            stopPolling();
            showToast('Đã dừng tiến trình quét.', 'info');
            resetToIdle();
        } else if (status.status === 'error') {
            stopPolling();
            showToast(status.error_message || 'Lỗi khi quét thư mục.', 'error');
            resetToIdle();
        }
    } catch {
        if (token !== state.scanToken) return;
        stopPolling();
        showToast('Lỗi khi kết nối với máy chủ.', 'error');
        resetToIdle();
    }
}

export function togglePauseScan() {
    const endpoint = state.scanPaused ? '/api/scan/resume' : '/api/scan/pause';

    apiFetch(endpoint, { method: 'POST' })
        .then(() => {
            if (state.scanPaused) {
                if (state.pausedAt) {
                    state.pausedDurationMs += Date.now() - state.pausedAt;
                    state.pausedAt = null;
                }
                showToast('Tiếp tục tiến trình quét...', 'success');
                updatePauseUI(false);
            } else {
                state.pausedAt = Date.now();
                showToast('Đang tạm dừng tiến trình quét...', 'info');
                updatePauseUI(true);
            }
        })
        .catch((err) => {
            showToast(err.message || 'Không thể thực hiện yêu cầu.', 'error');
        });
}

function resetPauseButtonMarkup() {
    if (!elements.btnPauseScan) return;
    elements.btnPauseScan.innerHTML = `
        <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <rect x="6" y="4" width="4" height="16"></rect>
            <rect x="14" y="4" width="4" height="16"></rect>
        </svg>
        <span id="btn-pause-text">Tạm dừng</span>
    `;
    elements.btnPauseText = document.getElementById('btn-pause-text');
}

export function updatePauseUI(isPaused) {
    if (!elements.btnPauseScan) return;
    if (isPaused === state.scanPaused) return;
    state.scanPaused = isPaused;

    if (isPaused) {
        elements.appStatusBadge.className = 'status-badge paused';
        elements.appStatusText.textContent = 'Đang tạm dừng';
        elements.btnPauseScan.innerHTML = `
            <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <polygon points="5 3 19 12 5 21 5 3"></polygon>
            </svg>
            <span id="btn-pause-text">Tiếp tục</span>
        `;
        elements.btnPauseText = document.getElementById('btn-pause-text');
    } else {
        elements.appStatusBadge.className = 'status-badge scanning';
        elements.appStatusText.textContent = 'Đang quét ảnh...';
        resetPauseButtonMarkup();
    }
}

export async function requestStopScan() {
    const confirmed = await showConfirm(
        'Bạn có chắc chắn muốn dừng tiến trình quét hiện tại không?',
        'Dừng tiến trình quét'
    );
    if (!confirmed) return;

    apiFetch('/api/scan/stop', { method: 'POST' })
        .then(() => {
            showToast('Đang dừng tiến trình quét, vui lòng chờ...', 'info');
        })
        .catch((err) => {
            showToast(err.message || 'Không thể dừng tiến trình.', 'error');
        });
}

export function resetToIdle() {
    stopPolling();
    state.isScanning = false;
    state.scanPaused = false;
    state.pausedAt = null;
    state.pausedDurationMs = 0;

    elements.btnScan.disabled = false;
    elements.scanProgressPanel.classList.add('hidden');
    if (elements.historyPanel.classList.contains('hidden')) {
        elements.emptyState.classList.remove('hidden');
    }
    elements.appStatusBadge.className = 'status-badge';
    elements.appStatusText.textContent = 'Sẵn sàng phân loại';

    resetPauseButtonMarkup();

    elements.configNaming.classList.add('disabled-before-scan');
    elements.configClustering.classList.add('disabled-before-scan');
    elements.configExport.classList.add('disabled-before-scan');
}

export function exportResults() {
    const exportDir = elements.exportDirInput.value.trim();
    if (!exportDir) {
        showToast('Vui lòng nhập đường dẫn thư mục xuất kết quả.', 'error');
        return;
    }

    const sourceDir = elements.sourceDirInput.value.trim();
    saveDirs(sourceDir, exportDir);

    const structureType = elements.exportStructureSelect.value || 'flat';
    const groupThreshold = parseInt(elements.exportThresholdSlider.value, 10) || 5;
    const excludeGroups = elements.exportExcludeCheckbox.checked;

    elements.btnExport.disabled = true;
    showToast('Đang thực hiện xuất và sắp xếp tệp tin ảnh...', 'info');

    apiFetch('/api/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            export_dir: exportDir,
            source_dir: sourceDir || null,
            structure_type: structureType,
            group_threshold: groupThreshold,
            exclude_groups_from_individuals: excludeGroups,
        }),
    })
        .then((summary) => {
            if (summary.success) {
                showToast(summary.message, 'success');
                triggerConfetti();
            } else {
                showToast('Xuất ảnh hoàn tất nhưng có một vài lỗi xảy ra.', 'warning');
            }
        })
        .catch((err) => {
            showToast(err.message || 'Không thể xuất ảnh.', 'error');
        })
        .finally(() => {
            elements.btnExport.disabled = false;
        });
}

export function refreshCacheSizeHint() {
    if (!elements.cacheSizeHint) return;
    apiFetch('/api/cache-info')
        .then((data) => {
            if (data.file_count === 0) {
                elements.cacheSizeHint.textContent = 'Cache: trống (0 file)';
            } else {
                elements.cacheSizeHint.textContent = `Cache: ${data.file_count} file (~${data.size_mb} MB)`;
            }
        })
        .catch(() => {
            elements.cacheSizeHint.textContent = 'Cache: —';
        });
}

export async function clearFaceCache() {
    const hasGroups = Object.keys(state.clusteredGroups).length > 0;
    let msg =
        'Xóa toàn bộ ảnh crop trong thư mục cache/?\n\n' +
        'Giúp giải phóng dung lượng ổ đĩa.';
    if (hasGroups) {
        msg +=
            '\n\nẢnh thumbnail trên lưới kết quả sẽ trống cho đến khi bạn quét lại ' +
            '(dữ liệu phân nhóm trong RAM vẫn giữ).';
    }
    const confirmed = await showConfirm(msg, 'Xóa cache ảnh crop');
    if (!confirmed) return;

    elements.btnClearCache.disabled = true;
    apiFetch('/api/clear-cache', { method: 'POST' })
        .then((data) => {
            showToast(data.message || 'Đã xóa cache.', 'success');
            refreshCacheSizeHint();
            if (data.had_session) {
                Object.values(state.clusteredGroups).forEach((group) => {
                    group.faces.forEach((f) => {
                        f.crop_image = '';
                    });
                });
                renderPeopleGrid();
                if (state.activeGroup) {
                    openGroupDetails(state.activeGroup.cluster_id);
                }
            }
        })
        .catch((err) => showToast(err.message || 'Không thể xóa cache.', 'error'))
        .finally(() => {
            elements.btnClearCache.disabled = false;
        });
}

export function createSamplePhotos() {
    elements.btnCreateSamples.disabled = true;
    showToast('Đang tạo bộ ảnh mẫu kỷ yếu giả lập...', 'info');

    apiFetch('/api/create-samples', { method: 'POST' })
        .then((data) => {
            elements.sourceDirInput.value = data.source_dir;
            elements.exportDirInput.value = data.export_dir;
            saveDirs(data.source_dir, data.export_dir);
            showToast(data.message, 'success');
        })
        .catch((err) => {
            showToast(err.message || 'Không thể tạo ảnh mẫu.', 'error');
        })
        .finally(() => {
            elements.btnCreateSamples.disabled = false;
        });
}

export function chooseDirectory(targetInput) {
    showToast('Đang mở hộp thoại chọn thư mục...', 'info');
    apiFetch('/api/choose-directory', { method: 'POST' })
        .then((data) => {
            if (data.directory) {
                targetInput.value = data.directory;
                saveDirs(elements.sourceDirInput?.value.trim(), elements.exportDirInput?.value.trim());
                showToast(`Đã chọn thư mục: ${data.directory}`, 'success');
            } else {
                showToast('Đã huỷ chọn thư mục.', 'warning');
            }
        })
        .catch((err) => {
            showToast(err.message || 'Không thể chọn thư mục.', 'error');
        });
}
