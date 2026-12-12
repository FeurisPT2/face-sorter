import { elements } from './state.js';
import {
    apiFetch,
    escapeHtml,
    getFolderName,
    showConfirm,
    showInfoDialog,
    showToast,
} from './utils.js';

export function fetchAndRenderHistory(onRescanDir) {
    apiFetch('/api/history')
        .then((events) => {
            renderHistoryDashboard(events, onRescanDir);
        })
        .catch((err) => {
            showToast(err.message || 'Không thể tải lịch sử hoạt động.', 'error');
        });
}

export function renderHistoryDashboard(events, onRescanDir) {
    const list = Array.isArray(events) ? events : [];
    const scanEvents = list.filter((e) => e.event_type === 'scan');
    const otherEvents = list.filter((e) => e.event_type !== 'scan');

    const totalScans = scanEvents.length;
    let totalFaces = 0;
    let totalDuration = 0;

    scanEvents.forEach((evt) => {
        totalFaces += evt.details?.faces_found || 0;
        totalDuration += evt.details?.duration_seconds || 0;
    });

    const avgDuration = totalScans > 0 ? totalDuration / totalScans : 0;

    if (elements.metricTotalBatches) {
        elements.metricTotalBatches.textContent = totalScans.toLocaleString('vi-VN');
    }
    if (elements.metricTotalDetectedFaces) {
        elements.metricTotalDetectedFaces.textContent = totalFaces.toLocaleString('vi-VN');
    }
    if (elements.metricAvgProcessTime) {
        elements.metricAvgProcessTime.textContent = `${avgDuration.toFixed(1)}s`;
    }

    if (elements.historyScansTbody) {
        elements.historyScansTbody.textContent = '';
        const tableEl = document.getElementById('history-scans-table');

        if (scanEvents.length === 0) {
            elements.historyScansEmpty.classList.remove('hidden');
            if (tableEl) tableEl.style.display = 'none';
        } else {
            elements.historyScansEmpty.classList.add('hidden');
            if (tableEl) tableEl.style.display = 'table';

            const sortedScans = [...scanEvents].sort((a, b) => b.id - a.id);
            const fragment = document.createDocumentFragment();

            sortedScans.forEach((evt) => {
                const details = evt.details || {};
                const dirPath = details.directory || details.source_dir || '';
                const folderName = getFolderName(dirPath);
                const totalFiles = details.total_files ?? details.files_count ?? 0;
                const facesFound = details.faces_found ?? 0;
                const detModel = details.detection_model || details.det_model || 'retinaface';
                const recModel = details.recognition_model || details.rec_model || 'arcface_r50';

                const dateObj = new Date(evt.timestamp ? evt.timestamp * 1000 : evt.id);
                const day = dateObj.getDate();
                const month = dateObj.getMonth() + 1;
                const year = dateObj.getFullYear();

                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td style="display: flex; align-items: center; gap: 12px;">
                        <div style="width: 32px; height: 32px; border-radius: 8px; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08); display: flex; align-items: center; justify-content: center; color: var(--text-muted); flex-shrink: 0;">
                            <svg style="width: 16px; height: 16px;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><polyline points="21 15 16 10 5 21"></polyline></svg>
                        </div>
                        <span style="font-weight: 700; color: var(--text-primary);">${escapeHtml(folderName)}</span>
                    </td>
                    <td style="line-height: 1.4;">
                        <span style="font-size: 14.5px; font-weight: 800; color: var(--text-primary);">${day < 10 ? '0' : ''}${day}</span><br>
                        <span style="font-size: 11px; color: var(--text-dim); font-weight: 700;">Tháng ${month}, ${year}</span>
                    </td>
                    <td style="text-align: right; font-weight: 700; color: var(--text-muted); font-family: monospace;">
                        ${Number(totalFiles).toLocaleString('vi-VN')}
                    </td>
                    <td style="text-align: right; font-weight: 700; color: var(--text-muted); font-family: monospace;">
                        ${Number(facesFound).toLocaleString('vi-VN')}
                    </td>
                    <td style="text-align: center;">
                        <span class="status-pill success">Success</span>
                    </td>
                    <td style="text-align: center;">
                        <div style="display: flex; align-items: center; justify-content: center; gap: 12px;">
                            <button class="btn-table-action btn-re-scan" title="Quét lại thư mục này" aria-label="Quét lại thư mục ${escapeHtml(folderName)}">
                                <svg style="width: 15px; height: 15px;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="23 4 23 10 17 10"></polyline><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path></svg>
                            </button>
                            <button class="btn-table-action btn-view-scan-details" title="Xem chi tiết thông số" aria-label="Xem chi tiết thông số lô quét ${escapeHtml(folderName)}">
                                <svg style="width: 15px; height: 15px;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line><polyline points="10 9 9 9 8 9"></polyline></svg>
                            </button>
                            <button class="btn-table-action btn-delete-scan-row" title="Xoá lịch sử lô này" aria-label="Xoá lịch sử lô ${escapeHtml(folderName)}">
                                <svg style="width: 15px; height: 15px;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path></svg>
                            </button>
                        </div>
                    </td>
                `;

                tr.querySelector('.btn-re-scan').addEventListener('click', (e) => {
                    e.stopPropagation();
                    if (dirPath && onRescanDir) {
                        onRescanDir(dirPath);
                    }
                });

                tr.querySelector('.btn-view-scan-details').addEventListener('click', (e) => {
                    e.stopPropagation();
                    const detFriendly =
                        detModel === 'scrfd'
                            ? 'SCRFD 10G (Ảnh tập thể)'
                            : detModel === 'yunet'
                              ? 'YuNet (Siêu nhanh)'
                              : 'RetinaFace (Cân bằng)';
                    const recFriendly =
                        recModel === 'sface'
                            ? 'SFace (Siêu nhanh)'
                            : recModel === 'glintr100' || recModel === 'arcface_r100'
                              ? 'Glint360K R100 FP32 (Cực nét)'
                              : 'ArcFace R50 (Cân bằng)';
                    showInfoDialog(
                        `• Thư mục: ${dirPath || 'N/A'}\n` +
                            `• Thời gian hoàn thành: ${dateObj.toLocaleString('vi-VN')}\n` +
                            `• Model phát hiện: ${detFriendly}\n` +
                            `• Model nhận diện: ${recFriendly}\n` +
                            `• Tổng thời gian: ${details.duration_seconds ? Number(details.duration_seconds).toFixed(1) : 0} giây\n` +
                            `• Số lượng ảnh: ${totalFiles}\n` +
                            `• Số mặt tìm thấy: ${facesFound}`,
                        'Thông tin chi tiết lô quét'
                    );
                });

                tr.querySelector('.btn-delete-scan-row').addEventListener('click', (e) => {
                    e.stopPropagation();
                    deleteHistoryEvent(evt.id, onRescanDir);
                });

                fragment.appendChild(tr);
            });

            elements.historyScansTbody.appendChild(fragment);
        }
    }

    if (elements.historyTimelineList) {
        elements.historyTimelineList.textContent = '';

        if (otherEvents.length === 0) {
            elements.historyOthersEmpty.classList.remove('hidden');
            elements.historyTimelineList.classList.add('hidden');
        } else {
            elements.historyOthersEmpty.classList.add('hidden');
            elements.historyTimelineList.classList.remove('hidden');
            renderHistoryTimeline(otherEvents);
        }
    }
}

export async function deleteHistoryEvent(eventId, onRescanDir) {
    const confirmed = await showConfirm(
        'Bạn có chắc chắn muốn xoá mục lịch sử này không?',
        'Xoá lịch sử'
    );
    if (!confirmed) return;

    apiFetch(`/api/history/delete/${eventId}`, { method: 'POST' })
        .then(() => {
            showToast('Đã xoá mục lịch sử thành công.', 'success');
            fetchAndRenderHistory(onRescanDir);
        })
        .catch((err) => {
            showToast(err.message || 'Không thể xoá mục lịch sử.', 'error');
        });
}

export function renderHistoryTimeline(events) {
    if (!events || events.length === 0) return;

    const sortedEvents = [...events].sort((a, b) => b.id - a.id);
    const fragment = document.createDocumentFragment();

    sortedEvents.forEach((evt) => {
        const item = document.createElement('div');
        item.className = `timeline-item ${escapeHtml(evt.event_type)}`;

        const dateObj = new Date(evt.timestamp ? evt.timestamp * 1000 : evt.id);
        const timeStr = dateObj.toLocaleTimeString('vi-VN', {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
        });
        const dateStr = dateObj.toLocaleDateString('vi-VN', {
            day: '2-digit',
            month: '2-digit',
            year: 'numeric',
        });

        let iconSvg = '';
        let title = '';
        let contentHtml = '';
        const details = evt.details || {};

        switch (evt.event_type) {
            case 'rename':
                iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><path d="M12 20h9"></path><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"></path></svg>`;
                title = 'Đổi tên thành viên';
                contentHtml = `
                    <div style="font-size: 13px; color: var(--text-muted); line-height: 1.5;">
                        Đã đổi tên nhóm từ <span style="text-decoration: line-through; color: var(--text-dim);">${escapeHtml(details.old_name || 'Chưa đặt tên')}</span> thành <strong style="color: var(--accent-indigo);">${escapeHtml(details.new_name || 'N/A')}</strong>.
                        <div style="font-size: 11px; color: var(--text-dim); margin-top: 4px;">ID Nhóm: <code style="font-family: monospace;">${escapeHtml(details.cluster_id || '')}</code></div>
                    </div>
                `;
                break;
            case 'move': {
                iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><polyline points="15 3 21 3 21 9"></polyline><polyline points="9 21 3 21 3 15"></polyline><line x1="21" y1="3" x2="14" y2="10"></line><line x1="3" y1="21" x2="10" y2="14"></line></svg>`;
                title = 'Di chuyển khuôn mặt';
                const fromName = details.from_group_name || 'Chưa đặt tên';
                const toName = details.to_group_name || details.target_name || 'Chưa đặt tên';
                const cropImg = details.face_crop_image
                    ? `<img src="${escapeHtml(details.face_crop_image)}" style="width: 44px; height: 44px; border-radius: 8px; object-fit: cover; border: 1px solid rgba(255,255,255,0.08);" alt="Face thumbnail" loading="lazy">`
                    : '';
                const countSuffix =
                    details.moved_count && details.moved_count > 1
                        ? ` (${Number(details.moved_count)} khuôn mặt)`
                        : '';
                contentHtml = `
                    <div style="font-size: 13px; color: var(--text-muted); display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
                        ${cropImg}
                        <div>
                            <div>Di chuyển khuôn mặt${escapeHtml(countSuffix)} từ nhóm <strong style="color: var(--text-primary);">${escapeHtml(fromName)}</strong> sang nhóm <strong style="color: #3b82f6;">${escapeHtml(toName)}</strong>.</div>
                            <div style="font-size: 11px; color: var(--text-dim); margin-top: 2px;">Tên ảnh gốc: <span style="font-family: monospace;">${escapeHtml(details.photo_name || '')}</span></div>
                        </div>
                    </div>
                `;
                break;
            }
            case 'merge': {
                iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path></svg>`;
                title = 'Gộp nhóm thành viên';
                const srcName = details.source_group_name || details.source_name || 'Chưa đặt tên';
                const tgtName = details.target_group_name || details.target_name || 'Chưa đặt tên';
                contentHtml = `
                    <div style="font-size: 13px; color: var(--text-muted); line-height: 1.5;">
                        Đã gộp nhóm <strong style="color: var(--text-primary);">${escapeHtml(srcName)}</strong> vào nhóm chính <strong style="color: #f59e0b;">${escapeHtml(tgtName)}</strong>.
                        <div style="margin-top: 4px;">• Số khuôn mặt đã chuyển: <strong style="color: var(--text-primary);">${Number(details.faces_moved_count || 0)}</strong></div>
                    </div>
                `;
                break;
            }
            case 'learn': {
                iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><path d="M9.5 2A5.5 5.5 0 0 0 4 7.5v1.4a2 2 0 0 1-.6 1.4L2 11.5V14h20v-2.5l-1.4-1.6a2 2 0 0 1-.6-1.4V7.5A5.5 5.5 0 0 0 14.5 2h-5Z"></path><path d="M8 21h8"></path><path d="M12 17v4"></path></svg>`;
                title = 'Huấn luyện học máy AI';
                const isSame = details.is_same !== undefined ? details.is_same : details.same;
                let answerText = '';
                if (details.skipped) {
                    answerText =
                        '<span style="color: var(--text-dim); font-style: italic;">Bỏ qua câu hỏi</span>';
                } else if (isSame === true) {
                    answerText =
                        '<span style="color: var(--accent-emerald); font-weight: 700;">Đúng, cùng một người</span>';
                } else if (isSame === false) {
                    answerText =
                        '<span style="color: #f43f5e; font-weight: 700;">Không, hai người khác nhau</span>';
                } else {
                    answerText =
                        '<span style="color: var(--text-dim); font-style: italic;">Bỏ qua câu hỏi</span>';
                }

                const nameA = details.face_a_name || details.name_a || 'Chưa đặt tên';
                const nameB = details.face_b_name || details.name_b || 'Chưa đặt tên';
                const cropA = details.face_a_crop
                    ? `<img src="${escapeHtml(details.face_a_crop)}" style="width: 38px; height: 38px; border-radius: 6px; object-fit: cover; border: 1px solid rgba(255,255,255,0.08);" alt="Face A" loading="lazy">`
                    : '';
                const cropB = details.face_b_crop
                    ? `<img src="${escapeHtml(details.face_b_crop)}" style="width: 38px; height: 38px; border-radius: 6px; object-fit: cover; border: 1px solid rgba(255,255,255,0.08);" alt="Face B" loading="lazy">`
                    : '';

                contentHtml = `
                    <div style="font-size: 13px; color: var(--text-muted); line-height: 1.5;">
                        <div>Phản hồi từ người dùng: ${answerText}</div>
                        <div style="display: flex; gap: 8px; margin-top: 8px; align-items: center; background: rgba(255,255,255,0.01); padding: 8px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.03);">
                            ${cropA}
                            <span style="font-size: 12px; color: var(--text-primary); font-weight: 500;">${escapeHtml(nameA)}</span>
                            <span style="color: var(--text-dim); font-weight: bold; margin: 0 4px;">⇆</span>
                            ${cropB}
                            <span style="font-size: 12px; color: var(--text-primary); font-weight: 500;">${escapeHtml(nameB)}</span>
                        </div>
                    </div>
                `;
                break;
            }
            default:
                iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><circle cx="12" cy="12" r="10"></circle></svg>`;
                title = 'Sự kiện hệ thống';
                contentHtml = `<pre style="font-size: 12px; color: var(--text-muted); font-family: monospace; white-space: pre-wrap;">${escapeHtml(JSON.stringify(details))}</pre>`;
        }

        item.innerHTML = `
            <div class="timeline-item-icon">${iconSvg}</div>
            <div class="timeline-item-content">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; width: 100%; flex-wrap: wrap;">
                    <div class="timeline-item-title">${escapeHtml(title)}</div>
                    <div class="timeline-item-time">${escapeHtml(timeStr)} - ${escapeHtml(dateStr)}</div>
                </div>
                <div class="timeline-item-desc" style="margin-top: 6px;">
                    ${contentHtml}
                </div>
            </div>
        `;

        fragment.appendChild(item);
    });

    elements.historyTimelineList.appendChild(fragment);
}

export async function clearHistory(onRescanDir) {
    const confirmed = await showConfirm(
        'Bạn có chắc chắn muốn xoá toàn bộ lịch sử hoạt động không? Hành động này sẽ xoá vĩnh viễn log các sự kiện cũ.',
        'Xoá toàn bộ lịch sử'
    );
    if (!confirmed) return;

    apiFetch('/api/history/clear', { method: 'POST' })
        .then(() => {
            showToast('Đã xoá sạch lịch sử hoạt động thành công.', 'success');
            fetchAndRenderHistory(onRescanDir);
        })
        .catch((err) => {
            showToast(err.message || 'Không thể xoá lịch sử.', 'error');
        });
}
