import { state, elements } from './state.js';
import { apiFetch, setImageSrc, showConfirm, showToast } from './utils.js';
import { renderPeopleGrid, updateSensitivityVisualizer } from './grid.js';
import { startNamingWizard } from './wizard.js';

export function refreshLearnStatsHint() {
    if (!elements.learnStatsHint) return;
    apiFetch('/api/learn/stats')
        .then((stats) => {
            const fb = stats.feedback_count || 0;
            const offset = stats.eps_offset || 0;
            if (fb === 0) {
                elements.learnStatsHint.textContent = 'Chưa có phản hồi — bấm nút trên để dạy AI.';
            } else {
                const sign = offset >= 0 ? '+' : '';
                elements.learnStatsHint.textContent = `Đã học ${fb} câu trả lời • chỉnh eps ${sign}${offset.toFixed(3)}`;
            }
        })
        .catch(() => {});
}

export function promptNamingWizardAfterScan() {
    const groups = Object.values(state.clusteredGroups);
    if (groups.length === 0) return;
    setTimeout(async () => {
        const start = await showConfirm(
            'Phân loại hoàn tất! Bạn có muốn đặt tên lần lượt từng người ngay bây giờ không?',
            'Đặt tên thành viên'
        );
        if (start) startNamingWizard();
    }, 350);
}

export function promptLearningAfterScan() {
    apiFetch('/api/learn/suggestions?limit=8')
        .then(async (data) => {
            const count = (data.suggestions || []).length;
            refreshLearnStatsHint();
            if (count === 0) {
                promptNamingWizardAfterScan();
                return;
            }
            const startLearn = await showConfirm(
                `AI tìm thấy ${count} cặp nhóm có thể cùng một người.\n\n` +
                    'Trả lời vài câu hỏi (giống Google Photos) để AI học và tối ưu phân loại?\n\n' +
                    '• Cùng người → gộp nhóm\n• Khác người → không gộp\n• Bỏ qua → hỏi lại sau',
                'Huấn luyện AI phân loại'
            );
            if (startLearn) {
                startLearningQuiz(true, data.suggestions);
            } else {
                promptNamingWizardAfterScan();
            }
        })
        .catch(() => promptNamingWizardAfterScan());
}

export function startLearningQuiz(fromScan = false, presetSuggestions = null) {
    state.learnFromScan = fromScan;
    const load = presetSuggestions
        ? Promise.resolve({ suggestions: presetSuggestions })
        : apiFetch('/api/learn/suggestions?limit=12');

    load
        .then((data) => {
            const suggestions = data.suggestions || [];
            if (suggestions.length === 0) {
                showToast('Không còn cặp nhóm nào cần xác nhận. AI đã khá chắc chắn!', 'info');
                if (fromScan) {
                    promptNamingWizardAfterScan();
                }
                return;
            }
            state.learnQueue = suggestions;
            state.learnIndex = 0;
            state.learnHistory = [];
            state.learnActive = true;
            elements.learnModal.classList.remove('hidden');
            renderLearnQuestion();
        })
        .catch((err) => {
            showToast(err.message || 'Không thể bắt đầu chế độ học.', 'error');
        });
}

function syncLearnItemFromGroups(item) {
    const ga = state.clusteredGroups[item.cluster_a];
    const gb = state.clusteredGroups[item.cluster_b];
    if (!ga || !gb) return false;
    item.person_a = ga.person_name;
    item.person_b = gb.person_name;
    item.face_count_a = ga.faces?.length || 0;
    item.face_count_b = gb.faces?.length || 0;
    item.sample_crop_a = ga.faces?.[0]?.crop_image || item.sample_crop_a;
    item.sample_crop_b = gb.faces?.[0]?.crop_image || item.sample_crop_b;
    item.face_a = ga.faces?.[0] || null;
    item.face_b = gb.faces?.[0] || null;
    return true;
}

function updateLearnPrevButton() {
    if (!elements.learnBtnPrev) return;
    elements.learnBtnPrev.disabled = state.learnIndex === 0 && state.learnHistory.length === 0;
}

function refreshLearnQueueFromServer(startIndex = 0) {
    return apiFetch('/api/learn/suggestions?limit=12').then((data) => {
        const suggestions = data.suggestions || [];
        if (suggestions.length === 0) {
            finishLearningQuiz();
            return false;
        }
        state.learnQueue = suggestions;
        state.learnIndex = Math.min(startIndex, suggestions.length - 1);
        renderLearnQuestion();
        return true;
    });
}

export function renderLearnQuestion() {
    const total = state.learnQueue.length;
    if (total === 0) {
        finishLearningQuiz();
        return;
    }

    while (state.learnIndex < total) {
        const item = state.learnQueue[state.learnIndex];
        if (syncLearnItemFromGroups(item)) {
            break;
        }
        state.learnIndex += 1;
    }

    if (state.learnIndex >= total) {
        showToast('Các nhóm đã thay đổi. Đang tải câu hỏi mới...', 'info');
        refreshLearnQueueFromServer(0).catch((err) => showToast(err.message, 'error'));
        return;
    }

    const item = state.learnQueue[state.learnIndex];
    const pct = ((state.learnIndex + 1) / total) * 100;
    elements.learnProgressText.textContent = `Câu hỏi ${state.learnIndex + 1} / ${total}`;
    elements.learnProgressBar.style.width = `${pct}%`;

    const simPct = Math.round((item.similarity || 0) * 100);
    elements.learnSimilarityText.textContent = `Độ giống nhau: ${simPct}% (khoảng cách cosine ${(item.cosine_distance || 0).toFixed(2)})`;

    setImageSrc(elements.learnAvatarA, item.sample_crop_a || '');
    setImageSrc(elements.learnAvatarB, item.sample_crop_b || '');
    elements.learnNameA.textContent = item.person_a || 'Nhóm A';
    elements.learnNameB.textContent = item.person_b || 'Nhóm B';
    elements.learnCountA.textContent = `${item.face_count_a || 0} ảnh khuôn mặt`;
    elements.learnCountB.textContent = `${item.face_count_b || 0} ảnh khuôn mặt`;

    elements.learnBtnSame.disabled = false;
    elements.learnBtnDifferent.disabled = false;
    elements.learnBtnSkip.disabled = false;
    updateLearnPrevButton();
}

function applyLearnResponse(data) {
    if (data.groups) {
        state.clusteredGroups = {};
        data.groups.forEach((g) => {
            state.clusteredGroups[g.cluster_id] = g;
        });
        elements.statTotalPeople.textContent = data.groups.length;
        renderPeopleGrid();
    }
    if (data.optimal_sensitivity != null) {
        state.sensitivity = data.optimal_sensitivity;
        elements.sensitivitySlider.value = data.optimal_sensitivity;
        elements.sensitivityValue.textContent = Number(data.optimal_sensitivity).toFixed(2);
        updateSensitivityVisualizer(data.optimal_sensitivity);
    }
    refreshLearnStatsHint();

    const suggestions = data.suggestions || [];
    if (suggestions.length > 0) {
        state.learnQueue = suggestions;
        state.learnIndex = 0;
        renderLearnQuestion();
    } else {
        finishLearningQuiz();
    }
}

export function learnGoBack() {
    if (state.learnIndex > 0) {
        state.learnIndex -= 1;
        renderLearnQuestion();
        return;
    }
    if (state.learnHistory.length === 0) return;

    const prev = state.learnHistory.pop();
    state.learnQueue = [
        prev.item,
        ...state.learnQueue.filter(
            (q) => !(q.cluster_a === prev.item.cluster_a && q.cluster_b === prev.item.cluster_b)
        ),
    ];
    state.learnIndex = 0;
    showToast('Chọn lại câu trước.', 'info');
    renderLearnQuestion();
}

export function submitLearnFeedback(same, skipped = false) {
    const item = state.learnQueue[state.learnIndex];
    if (!item) return;

    if (!syncLearnItemFromGroups(item)) {
        showToast('Nhóm không còn tồn tại. Đang tải câu hỏi mới...', 'info');
        refreshLearnQueueFromServer(0).catch((err) => showToast(err.message, 'error'));
        return;
    }

    elements.learnBtnSame.disabled = true;
    elements.learnBtnDifferent.disabled = true;
    elements.learnBtnSkip.disabled = true;
    if (elements.learnBtnPrev) elements.learnBtnPrev.disabled = true;

    apiFetch('/api/learn/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            cluster_a: item.cluster_a,
            cluster_b: item.cluster_b,
            same: skipped ? null : same,
            skipped,
            similarity: item.similarity,
        }),
    })
        .then((data) => {
            if (!skipped) {
                state.learnHistory.push({
                    item: { ...item },
                    same,
                    skipped,
                });
            }

            let msg =
                data.message ||
                (skipped
                    ? 'Đã bỏ qua câu hỏi.'
                    : same
                      ? 'Đã gộp — AI học cùng một người.'
                      : 'Đã ghi nhận — khác người.');
            if (data.merged) msg = 'Đã gộp hai nhóm thành một. AI cập nhật độ nhạy.';
            if (data.stale) msg = data.message || 'Nhóm đã thay đổi — đã tải câu hỏi mới.';
            showToast(msg, data.stale ? 'info' : 'success');

            applyLearnResponse(data);
        })
        .catch((err) => {
            showToast(err.message || 'Lỗi gửi phản hồi.', 'error');
            elements.learnBtnSame.disabled = false;
            elements.learnBtnDifferent.disabled = false;
            elements.learnBtnSkip.disabled = false;
            updateLearnPrevButton();
        });
}

export async function clearAllLearnData() {
    const confirmed = await showConfirm(
        'Xóa toàn bộ dữ liệu AI đã học?\n\n' +
            'Bao gồm: cặp cùng/khác người, lịch sử phản hồi, prototype tên, và chỉnh eps.\n' +
            'Phân nhóm hiện tại sẽ được tính lại không dùng offset học.',
        'Xóa dữ liệu học AI'
    );
    if (!confirmed) return;

    apiFetch('/api/learn/reset', { method: 'POST' })
        .then((data) => {
            showToast(data.message || 'Đã xóa dữ liệu học.', 'success');
            refreshLearnStatsHint();
            if (data.groups) {
                state.clusteredGroups = {};
                data.groups.forEach((g) => {
                    state.clusteredGroups[g.cluster_id] = g;
                });
                elements.statTotalPeople.textContent = data.groups.length;
                renderPeopleGrid();
            }
            if (data.optimal_sensitivity != null) {
                state.sensitivity = data.optimal_sensitivity;
                elements.sensitivitySlider.value = data.optimal_sensitivity;
                elements.sensitivityValue.textContent = Number(data.optimal_sensitivity).toFixed(2);
                updateSensitivityVisualizer(data.optimal_sensitivity);
            }
        })
        .catch((err) => showToast(err.message || 'Không thể xóa dữ liệu học.', 'error'));
}

export function finishLearningQuiz() {
    const shouldPromptWizard = state.learnFromScan;
    state.learnActive = false;
    state.learnFromScan = false;
    state.learnQueue = [];
    state.learnHistory = [];
    closeLearnModal();
    showToast('Hoàn tất phiên học! AI đã cập nhật phân loại.', 'success');
    refreshLearnStatsHint();
    if (shouldPromptWizard) {
        promptNamingWizardAfterScan();
    }
}

export function closeLearnModal() {
    state.learnActive = false;
    if (elements.learnModal) elements.learnModal.classList.add('hidden');
}
