import { state, elements } from './state.js';

export function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

export async function apiFetch(url, options = {}) {
    const res = await fetch(url, options);
    const contentType = res.headers.get('content-type') || '';
    let payload = null;
    if (contentType.includes('application/json')) {
        try {
            payload = await res.json();
        } catch {
            payload = null;
        }
    } else {
        try {
            payload = await res.text();
        } catch {
            payload = null;
        }
    }

    if (!res.ok) {
        const detail =
            (payload && typeof payload === 'object' && (payload.detail || payload.message)) ||
            (typeof payload === 'string' && payload.trim()) ||
            `HTTP ${res.status}`;
        throw new Error(detail);
    }
    return payload;
}

export function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

export function getFolderName(pathStr) {
    if (!pathStr) return 'N/A';
    const parts = pathStr.split(/[/\\]/);
    const cleanParts = parts.filter((p) => p.trim() !== '');
    return cleanParts.length > 0 ? cleanParts[cleanParts.length - 1] : pathStr;
}

export function setImageSrc(imgEl, src) {
    if (!imgEl) return;
    if (src) {
        imgEl.setAttribute('src', src);
    } else {
        imgEl.removeAttribute('src');
    }
}

export function setActiveTab(activeBtn, inactiveBtns = []) {
    if (activeBtn) {
        activeBtn.classList.add('active');
        activeBtn.setAttribute('aria-selected', 'true');
    }
    inactiveBtns.forEach((btn) => {
        if (btn) {
            btn.classList.remove('active');
            btn.setAttribute('aria-selected', 'false');
        }
    });
}

export function showToast(message, type = 'info') {
    if (!elements.toastContainer) return;
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;

    let iconSvg = '';
    if (type === 'success') {
        iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" style="width:20px;height:20px;color:#10b981;flex-shrink:0" aria-hidden="true"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>`;
    } else if (type === 'error') {
        iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" style="width:20px;height:20px;color:#ec4899;flex-shrink:0" aria-hidden="true"><circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line><line x1="9" y1="9" x2="15" y2="15"></line></svg>`;
    } else if (type === 'warning') {
        iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" style="width:20px;height:20px;color:#f59e0b;flex-shrink:0" aria-hidden="true"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>`;
    } else {
        iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" style="width:20px;height:20px;color:#6366f1;flex-shrink:0" aria-hidden="true"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line></svg>`;
    }

    toast.innerHTML = iconSvg;
    const textSpan = document.createElement('span');
    textSpan.textContent = message;
    toast.appendChild(textSpan);
    elements.toastContainer.appendChild(toast);

    setTimeout(() => {
        toast.style.animation = 'toast-slide-in 0.3s ease reverse forwards';
        setTimeout(() => {
            if (toast.parentNode) {
                toast.parentNode.removeChild(toast);
            }
        }, 300);
    }, 4000);
}

// --- Accessible Modal Focus Trap Helper ---
export function getFocusableElements(container) {
    if (!container) return [];
    return Array.from(
        container.querySelectorAll(
            'a[href], button:not([disabled]), input:not([disabled]):not(.hidden), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
        )
    ).filter((el) => el.offsetParent !== null);
}

export function trapModalFocus(modalEl, e) {
    if (e.key !== 'Tab' || !modalEl || modalEl.classList.contains('hidden')) return;
    const focusables = getFocusableElements(modalEl);
    if (focusables.length === 0) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
    }
}

// --- Custom Glassmorphic Dialog (replaces alert/confirm/prompt) ---
let activeDialogResolver = null;
let activeDialogMode = null;

export function isDialogOpen() {
    return Boolean(elements.appDialog && !elements.appDialog.classList.contains('hidden'));
}

export function closeActiveDialog(result = null) {
    if (!elements.appDialog) return;
    elements.appDialog.classList.add('hidden');
    const resolver = activeDialogResolver;
    activeDialogResolver = null;
    activeDialogMode = null;
    if (state.lastFocusedElement && typeof state.lastFocusedElement.focus === 'function') {
        state.lastFocusedElement.focus();
        state.lastFocusedElement = null;
    }
    if (resolver) resolver(result);
}

function openDialog({
    mode,
    title = 'Xác nhận',
    message = '',
    placeholder = '',
    defaultValue = '',
    confirmText = 'Đồng ý',
    cancelText = 'Hủy',
}) {
    if (activeDialogResolver) {
        closeActiveDialog(mode === 'prompt' ? null : false);
    }

    state.lastFocusedElement = document.activeElement;
    activeDialogMode = mode;

    elements.appDialogTitle.textContent = title;
    elements.appDialogMessage.textContent = message;
    elements.appDialogConfirm.textContent = confirmText;
    elements.appDialogCancel.textContent = cancelText;

    if (mode === 'info') {
        elements.appDialogCancel.classList.add('hidden');
    } else {
        elements.appDialogCancel.classList.remove('hidden');
    }

    if (mode === 'prompt') {
        elements.appDialogInput.classList.remove('hidden');
        elements.appDialogInput.placeholder = placeholder;
        elements.appDialogInput.value = defaultValue;
    } else {
        elements.appDialogInput.classList.add('hidden');
        elements.appDialogInput.value = '';
    }

    elements.appDialog.classList.remove('hidden');

    return new Promise((resolve) => {
        activeDialogResolver = resolve;

        const onConfirm = () => {
            cleanup();
            if (activeDialogMode === 'prompt') {
                closeActiveDialog(elements.appDialogInput.value);
            } else {
                closeActiveDialog(true);
            }
        };

        const onCancel = () => {
            cleanup();
            closeActiveDialog(activeDialogMode === 'prompt' ? null : false);
        };

        const onKeyDown = (e) => {
            if (e.key === 'Enter' && (activeDialogMode !== 'prompt' || document.activeElement === elements.appDialogInput)) {
                e.preventDefault();
                onConfirm();
            } else if (e.key === 'Escape') {
                e.preventDefault();
                onCancel();
            } else if (e.key === 'Tab') {
                trapModalFocus(elements.appDialog, e);
            }
        };

        function cleanup() {
            elements.appDialogConfirm.removeEventListener('click', onConfirm);
            elements.appDialogCancel.removeEventListener('click', onCancel);
            elements.appDialogBackdrop.removeEventListener('click', onCancel);
            elements.appDialog.removeEventListener('keydown', onKeyDown);
        }

        elements.appDialogConfirm.addEventListener('click', onConfirm);
        elements.appDialogCancel.addEventListener('click', onCancel);
        elements.appDialogBackdrop.addEventListener('click', onCancel);
        elements.appDialog.addEventListener('keydown', onKeyDown);

        setTimeout(() => {
            if (mode === 'prompt') {
                elements.appDialogInput.focus();
                elements.appDialogInput.select();
            } else {
                elements.appDialogConfirm.focus();
            }
        }, 20);
    });
}

export function showConfirm(message, title = 'Xác nhận') {
    return openDialog({ mode: 'confirm', title, message, confirmText: 'Đồng ý', cancelText: 'Hủy' });
}

export function showPrompt(message, defaultValue = '', title = 'Nhập thông tin') {
    return openDialog({
        mode: 'prompt',
        title,
        message,
        defaultValue,
        placeholder: 'Nhập tên...',
        confirmText: 'Xác nhận',
        cancelText: 'Hủy',
    });
}

export function showInfoDialog(message, title = 'Thông tin chi tiết') {
    return openDialog({ mode: 'info', title, message, confirmText: 'Đóng' });
}

// --- Offline Canvas Confetti Animation ---
export function triggerConfetti() {
    const canvas = elements.confettiCanvas;
    if (!canvas) return;
    if (state.confettiRafId) {
        cancelAnimationFrame(state.confettiRafId);
        state.confettiRafId = null;
    }

    const ctx = canvas.getContext('2d');
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;

    const colors = ['#6366f1', '#a855f7', '#ec4899', '#3b82f6', '#10b981', '#f59e0b'];
    const particles = [];

    for (let i = 0; i < 150; i++) {
        particles.push({
            x: Math.random() * canvas.width,
            y: Math.random() * canvas.height - canvas.height,
            size: Math.random() * 8 + 6,
            color: colors[Math.floor(Math.random() * colors.length)],
            speedX: Math.random() * 4 - 2,
            speedY: Math.random() * 6 + 4,
            rotation: Math.random() * 360,
            rotationSpeed: Math.random() * 4 - 2,
        });
    }

    const startTime = Date.now();

    function animate() {
        const elapsed = Date.now() - startTime;
        if (elapsed > 4000) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            state.confettiRafId = null;
            return;
        }

        ctx.clearRect(0, 0, canvas.width, canvas.height);

        particles.forEach((p) => {
            p.y += p.speedY;
            p.x += p.speedX;
            p.rotation += p.rotationSpeed;

            ctx.save();
            ctx.translate(p.x, p.y);
            ctx.rotate((p.rotation * Math.PI) / 180);
            ctx.fillStyle = p.color;
            ctx.fillRect(-p.size / 2, -p.size / 2, p.size, p.size);
            ctx.restore();

            if (p.y > canvas.height) {
                p.y = -10;
                p.x = Math.random() * canvas.width;
            }
        });

        state.confettiRafId = requestAnimationFrame(animate);
    }

    animate();
}
