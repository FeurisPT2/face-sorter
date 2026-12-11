import { state, elements } from './state.js';
import { apiFetch, setImageSrc, showPrompt, showToast } from './utils.js';
import { fetchClusters } from './grid.js';
import { updateTrayUI } from './tray.js';

export function clearSelection() {
    state.selectedFaceIds = [];
    document.querySelectorAll('.face-thumb-card').forEach((c) => {
        c.classList.remove('selected');
    });
}

export function toggleFaceSelection(faceId, faceCardElement) {
    if (!state.selectedFaceIds) {
        state.selectedFaceIds = [];
    }
    const index = state.selectedFaceIds.indexOf(faceId);
    if (index > -1) {
        state.selectedFaceIds.splice(index, 1);
        faceCardElement.classList.remove('selected');
    } else {
        state.selectedFaceIds.push(faceId);
        faceCardElement.classList.add('selected');
    }
}

export function openGroupDetails(clusterId) {
    const group = state.clusteredGroups[clusterId];
    if (!group) return;

    state.lastFocusedElement = document.activeElement;
    state.activeGroup = group;
    clearSelection();

    const firstFace = group.faces[0];
    setImageSrc(elements.modalAvatar, firstFace ? firstFace.crop_image : '');
    elements.modalPersonName.value = group.person_name;
    elements.modalPersonName.dataset.clusterId = clusterId;
    elements.modalPhotosCount.textContent = `Xuất hiện trong ${group.faces.length} ảnh gốc`;

    elements.modalFacesGallery.textContent = '';
    const fragment = document.createDocumentFragment();

    group.faces.forEach((face) => {
        const faceCard = document.createElement('div');
        faceCard.className = 'face-thumb-card';
        faceCard.draggable = true;
        faceCard.dataset.faceId = face.id;
        faceCard.setAttribute('role', 'button');
        faceCard.setAttribute('tabindex', '0');
        faceCard.setAttribute('aria-label', `Khuôn mặt trong ${face.original_image_name || 'ảnh'}`);

        const img = document.createElement('img');
        img.className = 'face-thumb';
        img.alt = 'Ảnh khuôn mặt';
        img.loading = 'lazy';
        img.decoding = 'async';
        setImageSrc(img, face.crop_image);
        faceCard.appendChild(img);

        if (face.is_suspicious) {
            const pct = Math.round((face.similarity || 0) * 100);
            const warningBadge = document.createElement('div');
            warningBadge.className = 'warning-badge warning-badge-pill';
            warningBadge.title = `Độ tương đồng thấp (${pct}%) - Có thể nhận diện sai`;
            warningBadge.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" style="width: 9px; height: 9px; color: #fff;" aria-hidden="true"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path></svg>`;
            const pctSpan = document.createElement('span');
            pctSpan.textContent = `${pct}%`;
            warningBadge.appendChild(pctSpan);
            faceCard.appendChild(warningBadge);
        }

        faceCard.addEventListener('click', (e) => {
            e.stopPropagation();
            if (e.ctrlKey || e.metaKey) {
                toggleFaceSelection(face.id, faceCard);
            } else {
                openLightbox(face);
            }
        });

        faceCard.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                openLightbox(face);
            } else if (e.key === ' ') {
                e.preventDefault();
                toggleFaceSelection(face.id, faceCard);
            }
        });

        faceCard.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            e.stopPropagation();

            state.contextMenuFace = face;
            const menu = elements.faceContextMenu;
            menu.style.left = `${e.clientX}px`;
            menu.style.top = `${e.clientY}px`;
            menu.classList.remove('hidden');

            // Clamp context menu to viewport bounds
            const rect = menu.getBoundingClientRect();
            const clampedLeft = Math.min(e.clientX, Math.max(8, window.innerWidth - rect.width - 8));
            const clampedTop = Math.min(e.clientY, Math.max(8, window.innerHeight - rect.height - 8));
            menu.style.left = `${clampedLeft}px`;
            menu.style.top = `${clampedTop}px`;
        });

        faceCard.addEventListener('dragstart', (e) => {
            if (state.selectedFaceIds && state.selectedFaceIds.includes(face.id)) {
                e.dataTransfer.setData('text/plain', JSON.stringify(state.selectedFaceIds));
                e.dataTransfer.setData('is_multiple', 'true');
            } else {
                clearSelection();
                e.dataTransfer.setData('text/plain', face.id);
                e.dataTransfer.setData('is_multiple', 'false');
            }
            faceCard.style.opacity = '0.4';

            // Make modal pass pointer/drop events through so person cards underneath are reachable
            elements.groupModal.classList.add('dragging-face');

            document.querySelectorAll('.person-card').forEach((c) => {
                if (c.dataset.clusterId !== clusterId) {
                    c.style.boxShadow = '0 0 10px rgba(99, 102, 241, 0.4)';
                }
            });
        });

        faceCard.addEventListener('dragend', () => {
            faceCard.style.opacity = '1';
            elements.groupModal.classList.remove('dragging-face');
            document.querySelectorAll('.person-card').forEach((c) => {
                c.style.boxShadow = '';
            });
        });

        fragment.appendChild(faceCard);
    });

    elements.modalFacesGallery.appendChild(fragment);
    elements.groupModal.classList.remove('hidden');
}

export function closeModal() {
    elements.groupModal.classList.remove('dragging-face');
    elements.groupModal.classList.add('hidden');
    state.activeGroup = null;
    clearSelection();
    if (state.lastFocusedElement && typeof state.lastFocusedElement.focus === 'function') {
        state.lastFocusedElement.focus();
        state.lastFocusedElement = null;
    }
}

export function savePersonName(e) {
    const clusterId = e.target.dataset.clusterId;
    const currentGroup = state.clusteredGroups[clusterId];
    const currentName = currentGroup ? currentGroup.person_name : '';
    const newName = e.target.value.trim();

    if (!newName) {
        showToast('Tên người không được để trống.', 'error');
        if (currentGroup) {
            e.target.value = currentName;
        }
        return;
    }

    // Avoid redundant API call & history pollution when name has not changed
    if (currentGroup && newName === currentName) {
        return;
    }

    apiFetch('/api/rename', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cluster_id: clusterId, new_name: newName }),
    })
        .then(() => {
            showToast(`Đã đổi tên thành "${newName}"`, 'success');
            fetchClusters(state.sensitivity);
        })
        .catch((err) => {
            showToast(err.message || 'Đổi tên thất bại.', 'error');
        });
}

export function moveFaceToGroup(faceId, targetClusterId) {
    const sourceGroup = state.activeGroup;
    if (sourceGroup && sourceGroup.cluster_id === targetClusterId) {
        return;
    }

    apiFetch('/api/move-face', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ face_id: faceId, target_cluster_id: targetClusterId }),
    })
        .then(() => {
            showToast('Đã chuyển khuôn mặt sang nhóm mới thành công.', 'success');
            state.trayFaces = state.trayFaces.filter((f) => f.id !== faceId);
            updateTrayUI();
            fetchClusters(state.sensitivity);
            closeModal();
        })
        .catch((err) => {
            showToast(err.message || 'Chuyển nhóm thất bại.', 'error');
        });
}

export function moveMultipleFacesToGroup(faceIds, targetClusterId) {
    if (!faceIds || faceIds.length === 0) return;
    showToast(`Đang di chuyển ${faceIds.length} ảnh...`, 'info');

    apiFetch('/api/move-faces', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ face_ids: faceIds, target_cluster_id: targetClusterId }),
    })
        .then(() => {
            showToast(`Đã chuyển toàn bộ ${faceIds.length} ảnh vào nhóm thành công!`, 'success');
            state.trayFaces = state.trayFaces.filter((f) => !faceIds.includes(f.id));
            updateTrayUI();
            fetchClusters(state.sensitivity);
            closeModal();
        })
        .catch((err) => {
            showToast(err.message || 'Di chuyển ảnh thất bại.', 'error');
        });
}

export async function createGroupFromSingleFace() {
    const face = state.contextMenuFace;
    if (!face) return;

    const selectedIds =
        state.selectedFaceIds &&
        state.selectedFaceIds.includes(face.id) &&
        state.selectedFaceIds.length > 1
            ? [...state.selectedFaceIds]
            : [face.id];

    const newName = await showPrompt(
        selectedIds.length > 1
            ? `Nhập tên cho nhóm mới chứa ${selectedIds.length} khuôn mặt đã chọn:`
            : 'Nhập tên cho nhóm mới:',
        '',
        'Tạo nhóm mới'
    );
    if (newName === null) return;

    const cleanName = newName.trim();
    if (!cleanName) {
        showToast('Tên nhóm không được để trống.', 'error');
        return;
    }

    const newClusterId = `custom_group_${Date.now()}`;
    showToast('Đang tạo nhóm mới...', 'info');

    try {
        await apiFetch('/api/rename', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ cluster_id: newClusterId, new_name: cleanName }),
        });

        await apiFetch('/api/move-faces', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ face_ids: selectedIds, target_cluster_id: newClusterId }),
        });

        showToast(`Đã tạo nhóm "${cleanName}" thành công!`, 'success');
        state.trayFaces = state.trayFaces.filter((f) => !selectedIds.includes(f.id));
        updateTrayUI();
        clearSelection();
        fetchClusters(state.sensitivity);
        closeModal();
    } catch (err) {
        showToast(err.message || 'Tạo nhóm mới thất bại.', 'error');
    }
}

export function hideFaceContextMenu() {
    if (elements.faceContextMenu) {
        elements.faceContextMenu.classList.add('hidden');
    }
}

export function openLightbox(face) {
    state.activeFaceData = face;
    elements.lightboxPhotoName.textContent = face.original_image_name || '';
    elements.lightboxPhotoPath.textContent = face.original_image || '';

    const url = face.id
        ? `/api/original-photo?face_id=${encodeURIComponent(face.id)}`
        : `/api/original-photo?path=${encodeURIComponent(face.original_image || '')}`;
    setImageSrc(elements.lightboxImage, url);
    elements.imageLightbox.classList.remove('hidden');
    elements.lightboxBbox.style.display = 'none';
}

export function alignLightboxBbox() {
    if (!state.activeFaceData) return;

    const face = state.activeFaceData;
    const img = elements.lightboxImage;

    if (img.naturalWidth === 0 || img.width === 0) return;

    const scaleX = img.width / img.naturalWidth;
    const scaleY = img.height / img.naturalHeight;

    const [x, y, w, h] = face.bbox;

    elements.lightboxBbox.style.left = `${x * scaleX}px`;
    elements.lightboxBbox.style.top = `${y * scaleY}px`;
    elements.lightboxBbox.style.width = `${w * scaleX}px`;
    elements.lightboxBbox.style.height = `${h * scaleY}px`;
    elements.lightboxBbox.style.display = 'block';
}

export function closeLightbox() {
    elements.imageLightbox.classList.add('hidden');
    setImageSrc(elements.lightboxImage, '');
    state.activeFaceData = null;
}
