import { state, elements } from './state.js';
import { apiFetch, setImageSrc, showToast, triggerConfetti } from './utils.js';
import { fetchClusters, renderPeopleGrid } from './grid.js';
import { closeLightbox, closeModal } from './modal.js';

export function startNamingWizard() {
    const groups = Object.values(state.clusteredGroups).filter(
        (g) => g.cluster_id !== 'person_unidentified'
    );
    if (groups.length === 0) {
        showToast('Không có nhóm người nào để đặt tên.', 'error');
        return;
    }

    closeModal();
    closeLightbox();

    state.wizardActive = true;
    state.wizardIndex = 0;
    state.wizardGroups = groups;
    state.wizardDirty = false;

    elements.wizardModal.classList.remove('hidden');
    showWizardStep(0);
}

export function showWizardStep(index) {
    if (index < 0 || index >= state.wizardGroups.length) return;

    state.wizardIndex = index;
    const group = state.wizardGroups[index];

    const total = state.wizardGroups.length;
    elements.wizardProgressText.textContent = `Người ${index + 1} / ${total}`;

    const pct = ((index + 1) / total) * 100;
    elements.wizardProgressBar.style.width = `${pct}%`;

    const firstFace = group.faces[0];
    setImageSrc(elements.wizardAvatar, firstFace ? firstFace.crop_image : '');

    elements.wizardNameInput.value = group.person_name;
    elements.wizardNameInput.dataset.clusterId = group.cluster_id;
    elements.wizardBtnPrev.disabled = index === 0;

    if (index === total - 1) {
        elements.wizardBtnNext.innerHTML = `
            Hoàn thành
            <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>
        `;
    } else {
        elements.wizardBtnNext.innerHTML = `
            Lưu &amp; Tiếp theo
            <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"></polyline></svg>
        `;
    }

    elements.wizardFacesGallery.textContent = '';
    const fragment = document.createDocumentFragment();

    group.faces.forEach((face) => {
        const wrapper = document.createElement('div');
        wrapper.className = 'wizard-face-wrapper';

        const img = document.createElement('img');
        img.className = 'wizard-face-thumb';
        img.alt = 'Ảnh khuôn mặt';
        img.loading = 'lazy';
        img.decoding = 'async';
        setImageSrc(img, face.crop_image);
        wrapper.appendChild(img);

        if (face.is_suspicious) {
            const pct = Math.round((face.similarity || 0) * 100);
            const dot = document.createElement('div');
            dot.className = 'warning-badge small wizard-warning-dot';
            dot.title = `Độ tương đồng thấp (${pct}%)`;
            dot.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="width: 10px; height: 10px;" aria-hidden="true"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path></svg>`;
            wrapper.appendChild(dot);
        }

        fragment.appendChild(wrapper);
    });

    elements.wizardFacesGallery.appendChild(fragment);

    setTimeout(() => {
        elements.wizardNameInput.focus();
        elements.wizardNameInput.select();
    }, 100);
}

export function saveAndNextWizard() {
    const index = state.wizardIndex;
    const group = state.wizardGroups[index];
    if (!group) return;

    const newName = elements.wizardNameInput.value.trim();
    if (!newName) {
        showToast('Tên người không được để trống.', 'error');
        elements.wizardNameInput.focus();
        return;
    }

    const advance = () => {
        if (index === state.wizardGroups.length - 1) {
            closeWizard();
            showToast('Tuyệt vời! Đã hoàn thành đặt tên cho tất cả mọi người.', 'success');
            triggerConfetti();
        } else {
            showWizardStep(index + 1);
        }
    };

    if (newName === group.person_name) {
        advance();
        return;
    }

    apiFetch('/api/rename', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cluster_id: group.cluster_id, new_name: newName }),
    })
        .then(() => {
            state.wizardDirty = true;
            group.person_name = newName;
            group.faces.forEach((f) => {
                f.person_name = newName;
            });
            if (state.clusteredGroups[group.cluster_id]) {
                state.clusteredGroups[group.cluster_id].person_name = newName;
                state.clusteredGroups[group.cluster_id].faces.forEach((f) => {
                    f.person_name = newName;
                });
            }

            renderPeopleGrid();

            if (state.activeGroup && state.activeGroup.cluster_id === group.cluster_id) {
                elements.modalPersonName.value = newName;
            }

            advance();
        })
        .catch((err) => {
            showToast(err.message || 'Đổi tên thất bại.', 'error');
        });
}

export function prevWizard() {
    if (state.wizardIndex > 0) {
        showWizardStep(state.wizardIndex - 1);
    }
}

export function skipWizard() {
    if (state.wizardIndex === state.wizardGroups.length - 1) {
        closeWizard();
        showToast('Đã đóng trình đặt tên.', 'info');
    } else {
        showWizardStep(state.wizardIndex + 1);
    }
}

export function closeWizard() {
    const shouldRefresh = state.wizardDirty;
    elements.wizardModal.classList.add('hidden');
    state.wizardActive = false;
    state.wizardGroups = [];
    state.wizardDirty = false;

    if (shouldRefresh) {
        fetchClusters(state.sensitivity);
    }
}
