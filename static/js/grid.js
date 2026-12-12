import { state, elements } from './state.js';
import { apiFetch, debounce, setImageSrc, showConfirm, showToast } from './utils.js';
import { openGroupDetails, moveFaceToGroup, moveMultipleFacesToGroup } from './modal.js';
import { startNamingWizard } from './wizard.js';

export const debouncedCluster = debounce((sensitivity) => {
    fetchClusters(sensitivity);
}, 200);

function applyClusterGroupsToUI(groups) {
    state.clusteredGroups = {};
    groups.forEach((g) => {
        state.clusteredGroups[g.cluster_id] = g;
    });

    const mainCount = groups.filter((g) => g.cluster_id !== 'person_unidentified').length;
    const hasBucket = groups.length !== mainCount;
    elements.statTotalPeople.textContent = hasBucket
        ? `${mainCount} (+lẻ)`
        : String(groups.length);
    elements.statTotalPeople.title = hasBucket
        ? `${mainCount} nhóm chính + 1 nhóm ảnh lẻ chưa xác định`
        : `${groups.length} nhóm`;

    renderPeopleGrid();

    if (state.activeGroup && state.clusteredGroups[state.activeGroup.cluster_id]) {
        openGroupDetails(state.activeGroup.cluster_id);
    }

    if (groups.length > 0) {
        elements.configNaming.classList.remove('disabled-before-scan');
    }
}

export function fetchClusters(sensitivity, triggerWizardAfterFetch = false) {
    elements.appStatusBadge.className = 'status-badge scanning';
    elements.appStatusText.textContent = 'Đang xếp nhóm khuôn mặt...';

    const eps = (1.0 - sensitivity).toFixed(2);
    const method = encodeURIComponent(state.clusteringMethod || 'agglomerative');
    const targetPeople = state.targetPeople && state.targetPeople > 0 ? state.targetPeople : 0;
    const groupUnidentified = state.groupUnidentified ? 'true' : 'false';
    return apiFetch(
        `/api/cluster?eps=${eps}&method=${method}&target_people=${targetPeople}&group_unidentified=${groupUnidentified}`
    )
        .then((groups) => {
            applyClusterGroupsToUI(groups);
            elements.appStatusBadge.className = 'status-badge done';
            elements.appStatusText.textContent = 'Đã cập nhật phân loại';

            if (triggerWizardAfterFetch && groups.length > 0) {
                setTimeout(async () => {
                    const start = await showConfirm(
                        'Phân loại hoàn tất! Bạn có muốn đặt tên lần lượt từng người ngay bây giờ không?',
                        'Đặt tên thành viên'
                    );
                    if (start) {
                        startNamingWizard();
                    }
                }, 400);
            }
            return groups;
        })
        .catch(() => {
            showToast('Không thể phân cụm khuôn mặt.', 'error');
        });
}

export function renderPeopleGrid() {
    elements.emptyState.classList.add('hidden');
    elements.resultsGridPanel.classList.remove('hidden');
    elements.peopleGrid.textContent = '';

    let groups = Object.values(state.clusteredGroups).map((g) => {
        let suspiciousCount = 0;
        for (const f of g.faces) {
            if (f.is_suspicious) suspiciousCount += 1;
        }
        return { group: g, suspiciousCount };
    });

    if (state.activeFilter === 'warnings') {
        groups = groups.filter((item) => item.suspiciousCount > 0);
    }

    groups.sort((a, b) => {
        if (state.sortByOption === 'size_desc') {
            const aUnid = a.group.cluster_id === 'person_unidentified';
            const bUnid = b.group.cluster_id === 'person_unidentified';
            if (aUnid !== bUnid) return aUnid ? 1 : -1;
            return b.group.faces.length - a.group.faces.length;
        }
        if (state.sortByOption === 'size_asc') {
            return a.group.faces.length - b.group.faces.length;
        }
        if (state.sortByOption === 'name_asc') {
            return a.group.person_name.localeCompare(b.group.person_name, 'vi', {
                numeric: true,
                sensitivity: 'base',
            });
        }
        if (state.sortByOption === 'warnings_desc') {
            if (a.suspiciousCount !== b.suspiciousCount) {
                return b.suspiciousCount - a.suspiciousCount;
            }
            return b.group.faces.length - a.group.faces.length;
        }
        return 0;
    });

    if (groups.length === 0) {
        const p = document.createElement('p');
        p.className = 'no-results';
        p.textContent = 'Không có nhóm khuôn mặt nào khớp với bộ lọc.';
        elements.peopleGrid.appendChild(p);
        return;
    }

    const fragment = document.createDocumentFragment();

    groups.forEach(({ group, suspiciousCount }) => {
        const card = document.createElement('div');
        card.className =
            group.cluster_id === 'person_unidentified'
                ? 'person-card person-card-unidentified'
                : 'person-card';
        card.dataset.clusterId = group.cluster_id;
        card.setAttribute('role', 'button');
        card.setAttribute('tabindex', '0');
        card.setAttribute('aria-label', `${group.person_name}, ${group.faces.length} ảnh`);

        const avatarWrapper = document.createElement('div');
        avatarWrapper.className = 'person-avatar-wrapper';

        const img = document.createElement('img');
        img.className = 'person-avatar';
        img.alt = `Ảnh đại diện ${group.person_name}`;
        img.loading = 'lazy';
        img.decoding = 'async';
        const firstFace = group.faces[0];
        setImageSrc(img, firstFace ? firstFace.crop_image : '');
        avatarWrapper.appendChild(img);

        if (suspiciousCount > 0) {
            const alertBadge = document.createElement('div');
            alertBadge.className = 'person-alert-badge person-alert-badge-count';
            alertBadge.title = `Nhóm này có chứa ${suspiciousCount} khuôn mặt nghi ngờ không khớp`;
            alertBadge.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" style="width: 9px; height: 9px; color: #fff;" aria-hidden="true"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path></svg>`;
            const countSpan = document.createElement('span');
            countSpan.textContent = String(suspiciousCount);
            alertBadge.appendChild(countSpan);
            avatarWrapper.appendChild(alertBadge);
        }

        const nameWrapper = document.createElement('div');
        nameWrapper.className = 'person-name-wrapper';
        const nameSpan = document.createElement('span');
        nameSpan.className = 'person-name';
        nameSpan.title = group.person_name;
        nameSpan.textContent = group.person_name;
        nameWrapper.appendChild(nameSpan);

        const countBadge = document.createElement('span');
        countBadge.className = 'person-count';
        countBadge.textContent = `${group.faces.length} ảnh`;

        card.appendChild(avatarWrapper);
        card.appendChild(nameWrapper);
        card.appendChild(countBadge);

        card.addEventListener('click', () => openGroupDetails(group.cluster_id));
        card.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                openGroupDetails(group.cluster_id);
            }
        });

        card.addEventListener('dragover', (e) => {
            e.preventDefault();
            card.classList.add('drag-over');
        });

        card.addEventListener('dragleave', () => {
            card.classList.remove('drag-over');
        });

        card.addEventListener('drop', async (e) => {
            e.preventDefault();
            card.classList.remove('drag-over');

            const rawData = e.dataTransfer.getData('text/plain');
            const targetClusterId = card.dataset.clusterId;
            const isFromTray = e.dataTransfer.getData('source/tray') === 'true';
            const isMultiple = e.dataTransfer.getData('is_multiple') === 'true';

            if (!rawData || !targetClusterId) return;

            if (isMultiple) {
                try {
                    const faceIds = JSON.parse(rawData);
                    if (Array.isArray(faceIds) && faceIds.length > 0) {
                        moveMultipleFacesToGroup(faceIds, targetClusterId);
                    }
                } catch (err) {
                    console.error('Lỗi parse JSON khi kéo thả nhiều ảnh:', err);
                }
            } else if (isFromTray && state.trayFaces.length > 1) {
                const choice = await showConfirm(
                    `Bạn muốn di chuyển TOÀN BỘ ${state.trayFaces.length} ảnh trong khay vào nhóm này?\n\n• Đồng ý: Di chuyển toàn bộ ${state.trayFaces.length} ảnh.\n• Hủy: Chỉ di chuyển duy nhất ảnh vừa kéo.`,
                    'Di chuyển ảnh từ khay'
                );
                if (choice) {
                    moveMultipleFacesToGroup(
                        state.trayFaces.map((f) => f.id),
                        targetClusterId
                    );
                } else {
                    moveFaceToGroup(rawData, targetClusterId);
                }
            } else {
                moveFaceToGroup(rawData, targetClusterId);
            }
        });

        fragment.appendChild(card);
    });

    elements.peopleGrid.appendChild(fragment);
}

export function triggerAutoTune() {
    if (!elements.btnAutoTune) return;

    elements.btnAutoTune.disabled = true;
    const originalContent = elements.btnAutoTune.innerHTML;
    elements.btnAutoTune.innerHTML = `
        <svg class="btn-icon spinner-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="width:16px;height:16px;animation:spin-clockwise 1s linear infinite;" aria-hidden="true"><line x1="12" y1="2" x2="12" y2="6"></line><line x1="12" y1="18" x2="12" y2="22"></line><line x1="4.93" y1="4.93" x2="7.76" y2="7.76"></line><line x1="16.24" y1="16.24" x2="19.07" y2="19.07"></line><line x1="2" y1="12" x2="6" y2="12"></line><line x1="18" y1="12" x2="22" y2="12"></line><line x1="4.93" y1="19.07" x2="7.76" y2="16.24"></line><line x1="16.24" y1="7.76" x2="19.07" y2="4.93"></line></svg>
        Đang tối ưu hóa...
    `;

    showToast('Đang phân tích đặc trưng để tìm độ nhạy tốt nhất...', 'info');

    const method = state.clusteringMethod || 'agglomerative';
    const targetPeople = state.targetPeople && state.targetPeople > 0 ? state.targetPeople : 0;
    const groupUnidentified = Boolean(state.groupUnidentified);
    apiFetch('/api/auto-tune', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            method,
            target_people: targetPeople,
            group_unidentified: groupUnidentified,
        }),
    })
        .then((data) => {
            const optimalSensitivity = data.optimal_sensitivity;
            const groupsHint =
                data.main_groups != null ? ` • ${data.main_groups} nhóm chính` : '';
            showToast(
                `Đã tối ưu: Độ nhạy = ${optimalSensitivity.toFixed(2)}${groupsHint}`,
                'success'
            );

            elements.sensitivitySlider.value = optimalSensitivity;
            elements.sensitivityValue.textContent = optimalSensitivity.toFixed(2);
            state.sensitivity = optimalSensitivity;

            updateSensitivityVisualizer(optimalSensitivity);
            fetchClusters(optimalSensitivity);
        })
        .catch((err) => {
            showToast(err.message, 'error');
        })
        .finally(() => {
            elements.btnAutoTune.disabled = false;
            elements.btnAutoTune.innerHTML = originalContent;
        });
}

export function triggerAssignUnidentified() {
    if (!elements.btnAssignUnidentified) return;

    elements.btnAssignUnidentified.disabled = true;
    const originalText = elements.btnAssignUnidentified.textContent;
    elements.btnAssignUnidentified.textContent = 'Đang đối chiếu đa góc nhìn...';

    apiFetch('/api/assign-unidentified', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
    })
        .then((data) => {
            if (Array.isArray(data.groups)) {
                applyClusterGroupsToUI(data.groups);
            }
            showToast(
                data.message || `Đã gán thêm ${data.assigned_count || 0} ảnh lẻ.`,
                data.assigned_count > 0 ? 'success' : 'info'
            );
        })
        .catch((err) => {
            showToast(err.message || 'Không thể phân loại lại ảnh lẻ.', 'error');
        })
        .finally(() => {
            elements.btnAssignUnidentified.disabled = false;
            elements.btnAssignUnidentified.textContent = originalText;
        });
}

export function updateSensitivityVisualizer(val) {
    if (!elements.sensitivityExplain) return;
    const nodes = [elements.visNode1, elements.visNode2, elements.visNode3, elements.visNode4];

    if (val < 0.45) {
        elements.sensitivityExplain.textContent = 'Gộp rộng (Ít nhóm to, nguy cơ nhầm lẫn cao)';
        elements.sensitivityExplain.style.color = '#f43f5e';
        nodes.forEach((n, idx) => {
            n.style.background = 'var(--accent-indigo)';
            n.style.boxShadow = '0 0 10px var(--accent-indigo)';
            n.style.transform = `translateX(${(idx - 1.5) * 4}px)`;
        });
    } else if (val >= 0.45 && val <= 0.65) {
        elements.sensitivityExplain.textContent = 'Phân nhóm cân bằng (Tối ưu - Khuyến nghị)';
        elements.sensitivityExplain.style.color = 'var(--accent-emerald)';
        nodes.forEach((n, idx) => {
            if (idx < 2) {
                n.style.background = 'var(--accent-indigo)';
                n.style.boxShadow = '0 0 10px var(--accent-indigo)';
                n.style.transform = 'translateX(-12px)';
            } else {
                n.style.background = 'var(--accent-pink)';
                n.style.boxShadow = '0 0 10px var(--accent-pink)';
                n.style.transform = 'translateX(12px)';
            }
        });
    } else {
        elements.sensitivityExplain.textContent =
            'Phân nhóm nghiêm ngặt (Dễ bị chia tách một người thành nhiều nhóm)';
        elements.sensitivityExplain.style.color = '#f59e0b';
        const colors = [
            'var(--accent-indigo)',
            'var(--accent-purple)',
            'var(--accent-pink)',
            'var(--accent-emerald)',
        ];
        nodes.forEach((n, idx) => {
            n.style.background = colors[idx];
            n.style.boxShadow = `0 0 10px ${colors[idx]}`;
            n.style.transform = `translateX(${(idx - 1.5) * 20}px)`;
        });
    }
}

export function updateStructureVisualizer(type) {
    if (!elements.structurePreview) return;

    let treeText = '';
    if (type === 'person_first') {
        treeText =
            '📂 output/\n├── 📂 Nguyễn Văn A/\n│   ├── 📂 Lớp 12A/\n│   │   └── 📄 anh_chan_dung.jpg\n│   └── 📂 Lớp 12B/\n│       └── 📄 anh_nhom.jpg\n└── 📂 Trần Thị B/\n    └── 📂 Lớp 12A/\n        └── 📄 anh_chup_chung.jpg';
    } else if (type === 'subdir_first') {
        treeText =
            '📂 output/\n├── 📂 Lớp 12A/\n│   ├── 📂 Nguyễn Văn A/\n│   │   └── 📄 anh_chan_dung.jpg\n│   └── 📂 Trần Thị B/\n│       └── 📄 anh_chup_chung.jpg\n└── 📂 Lớp 12B/\n    └── 📂 Nguyễn Văn A/\n        └── 📄 anh_nhom.jpg';
    } else {
        treeText =
            '📂 output/\n├── 📂 Nguyễn Văn A/\n│   ├── 📄 anh_chan_dung.jpg\n│   └── 📄 anh_nhom.jpg\n└── 📂 Trần Thị B/\n    └── 📄 anh_chup_chung.jpg';
    }

    elements.structurePreview.textContent = treeText;
}
