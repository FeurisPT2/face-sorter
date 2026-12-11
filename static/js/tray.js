import { state, elements } from './state.js';
import { apiFetch, setImageSrc, showPrompt, showToast } from './utils.js';
import { fetchClusters } from './grid.js';
import { closeModal, openLightbox } from './modal.js';

export function addFaceToTray(face, silent = false) {
    if (state.trayFaces.some((f) => f.id === face.id)) {
        if (!silent) {
            showToast('Khuôn mặt này đã có trong khay sắp xếp.', 'info');
        }
        return false;
    }

    state.trayFaces.push(face);
    updateTrayUI();
    if (!silent) {
        showToast('Đã thêm khuôn mặt vào khay sắp xếp tạm thời.', 'success');
    }
    return true;
}

export function updateTrayUI() {
    const count = state.trayFaces.length;
    if (!elements.trayCountBadge) return;

    elements.trayCountBadge.textContent = String(count);

    if (count === 0) {
        elements.trayEmptyState.classList.remove('hidden');
        elements.trayFacesList.classList.add('hidden');
        elements.btnTrayCreateGroup.disabled = true;
        elements.btnTrayClear.disabled = true;
        elements.sortTray.classList.add('hidden-tray');
    } else {
        elements.trayEmptyState.classList.add('hidden');
        elements.trayFacesList.classList.remove('hidden');
        elements.btnTrayCreateGroup.disabled = false;
        elements.btnTrayClear.disabled = false;
        elements.sortTray.classList.remove('hidden-tray');
    }

    elements.trayFacesList.textContent = '';
    const fragment = document.createDocumentFragment();

    state.trayFaces.forEach((face) => {
        const card = document.createElement('div');
        card.className = 'tray-face-card';
        card.draggable = true;
        card.dataset.faceId = face.id;
        card.setAttribute('role', 'button');
        card.setAttribute('tabindex', '0');
        card.setAttribute('aria-label', `Khuôn mặt trong khay (${face.original_image_name || 'ảnh'})`);

        const img = document.createElement('img');
        img.className = 'tray-face-thumb';
        img.alt = 'Khuôn mặt trong khay';
        img.loading = 'lazy';
        img.decoding = 'async';
        setImageSrc(img, face.crop_image);
        card.appendChild(img);

        const removeBtn = document.createElement('button');
        removeBtn.className = 'btn-tray-remove-face';
        removeBtn.title = 'Xoá khỏi khay';
        removeBtn.setAttribute('aria-label', 'Xoá khuôn mặt khỏi khay');
        removeBtn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>`;
        removeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            removeFaceFromTray(face.id);
        });
        card.appendChild(removeBtn);

        card.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            removeFaceFromTray(face.id);
            showToast('Đã xóa khỏi khay.', 'info');
        });

        card.addEventListener('click', () => {
            openLightbox(face);
        });

        card.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                openLightbox(face);
            }
        });

        card.addEventListener('dragstart', (e) => {
            e.dataTransfer.setData('text/plain', face.id);
            e.dataTransfer.setData('source/tray', 'true');
            card.style.opacity = '0.4';

            document.querySelectorAll('.person-card').forEach((c) => {
                c.style.boxShadow = '0 0 15px rgba(16, 185, 129, 0.5)';
                const hint = document.createElement('div');
                hint.className = 'person-card-tray-merge-hint';
                hint.textContent = 'Gộp vào đây';
                c.appendChild(hint);
            });
        });

        card.addEventListener('dragend', () => {
            card.style.opacity = '1';
            document.querySelectorAll('.person-card').forEach((c) => {
                c.style.boxShadow = '';
                const hint = c.querySelector('.person-card-tray-merge-hint');
                if (hint) hint.remove();
            });
        });

        fragment.appendChild(card);
    });

    elements.trayFacesList.appendChild(fragment);
}

export function removeFaceFromTray(faceId) {
    state.trayFaces = state.trayFaces.filter((f) => f.id !== faceId);
    updateTrayUI();
}

export function clearTray() {
    state.trayFaces = [];
    updateTrayUI();
    showToast('Đã dọn sạch khay sắp xếp.', 'info');
}

export async function createGroupFromTray() {
    if (state.trayFaces.length === 0) return;

    const newName = await showPrompt(
        `Nhập tên cho nhóm mới chứa ${state.trayFaces.length} ảnh này:`,
        '',
        'Tạo nhóm mới từ khay'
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

        const faceIds = state.trayFaces.map((f) => f.id);
        await apiFetch('/api/move-faces', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ face_ids: faceIds, target_cluster_id: newClusterId }),
        });

        showToast(`Đã tạo nhóm "${cleanName}" thành công!`, 'success');
        state.trayFaces = [];
        updateTrayUI();
        fetchClusters(state.sensitivity);
        closeModal();
    } catch (err) {
        showToast(err.message || 'Tạo nhóm mới thất bại.', 'error');
    }
}
