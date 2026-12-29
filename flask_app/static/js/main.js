/* main.js - NEURA */

// ── Neural-net background animation ──────────────────────────────────────────
(function () {
    var canvas = document.getElementById('neural-bg');
    if (!canvas) return;

    var ctx        = canvas.getContext('2d');
    var W, H;
    var mouse      = { x: -9999, y: -9999 };
    var nodes      = [];
    var NODE_COUNT = 250;
    var LINK_DIST  = 110;
    var MOUSE_LINE = 180;
    var REPEL_R    = 185;
    var MAX_SPEED  = 1.1;

    function resize() {
        W = canvas.width  = window.innerWidth;
        H = canvas.height = window.innerHeight;
    }

    function spawn() {
        nodes = [];
        for (var i = 0; i < NODE_COUNT; i++) {
            var a = Math.random() * Math.PI * 2;
            var s = 0.3 + Math.random() * 0.55;
            nodes.push({
                x:  Math.random() * W,
                y:  Math.random() * H,
                vx: Math.cos(a) * s,
                vy: Math.sin(a) * s,
                r:  1.5 + Math.random() * 1.5
            });
        }
    }

    function isDark() {
        return document.documentElement.getAttribute('data-theme') === 'dark';
    }

    function loop() {
        ctx.clearRect(0, 0, W, H);
        var dark      = isDark();
        var nodeRgb   = dark ? '59,130,246'  : '29,78,216';
        var mouseRgb  = dark ? '99,179,237'  : '29,78,216';
        var nodeAlpha = dark ? 0.65 : 0.38;
        var lineMax   = dark ? 0.34 : 0.20;
        var mlMax     = dark ? 0.52 : 0.32;

        for (var i = 0; i < nodes.length; i++) {
            var n  = nodes[i];
            var dx = mouse.x - n.x;
            var dy = mouse.y - n.y;
            var d  = Math.sqrt(dx * dx + dy * dy);
            if (d < REPEL_R && d > 0.5) {
                var f = ((REPEL_R - d) / REPEL_R) * 0.022;
                n.vx -= (dx / d) * f;
                n.vy -= (dy / d) * f;
            }
            var spd = Math.sqrt(n.vx * n.vx + n.vy * n.vy);
            if (spd > MAX_SPEED) { n.vx = (n.vx / spd) * MAX_SPEED; n.vy = (n.vy / spd) * MAX_SPEED; }
            if (spd < 0.25)      { n.vx *= 1.04; n.vy *= 1.04; }
            n.x += n.vx;
            n.y += n.vy;
            if (n.x < 0) { n.x = 0; n.vx =  Math.abs(n.vx); }
            if (n.x > W) { n.x = W; n.vx = -Math.abs(n.vx); }
            if (n.y < 0) { n.y = 0; n.vy =  Math.abs(n.vy); }
            if (n.y > H) { n.y = H; n.vy = -Math.abs(n.vy); }
        }

        for (var i = 0; i < nodes.length - 1; i++) {
            for (var j = i + 1; j < nodes.length; j++) {
                var dx = nodes[j].x - nodes[i].x;
                var dy = nodes[j].y - nodes[i].y;
                var d  = Math.sqrt(dx * dx + dy * dy);
                if (d < LINK_DIST) {
                    ctx.beginPath();
                    ctx.moveTo(nodes[i].x, nodes[i].y);
                    ctx.lineTo(nodes[j].x, nodes[j].y);
                    ctx.strokeStyle = 'rgba(' + nodeRgb + ',' + ((1 - d / LINK_DIST) * lineMax) + ')';
                    ctx.lineWidth   = 0.75;
                    ctx.stroke();
                }
            }
        }

        for (var i = 0; i < nodes.length; i++) {
            var n  = nodes[i];
            var dx = mouse.x - n.x;
            var dy = mouse.y - n.y;
            var d  = Math.sqrt(dx * dx + dy * dy);
            if (d < MOUSE_LINE) {
                ctx.beginPath();
                ctx.moveTo(n.x, n.y);
                ctx.lineTo(mouse.x, mouse.y);
                ctx.strokeStyle = 'rgba(' + mouseRgb + ',' + ((1 - d / MOUSE_LINE) * mlMax) + ')';
                ctx.lineWidth   = 0.75;
                ctx.stroke();
            }
        }

        for (var i = 0; i < nodes.length; i++) {
            var n = nodes[i];
            ctx.beginPath();
            ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(' + nodeRgb + ',' + nodeAlpha + ')';
            ctx.fill();
        }

        requestAnimationFrame(loop);
    }

    resize();
    spawn();
    requestAnimationFrame(loop);

    window.addEventListener('resize', resize);
    window.addEventListener('mousemove', function (e) { mouse.x = e.clientX; mouse.y = e.clientY; });
    document.addEventListener('mouseleave', function () { mouse.x = -9999; mouse.y = -9999; });
})();

document.addEventListener('DOMContentLoaded', function () {

    // ── Dark / light theme toggle ─────────────────────────────────────────────
    const toggleBtn = document.getElementById('theme-toggle');
    if (toggleBtn) {
        toggleBtn.addEventListener('click', function () {
            const current = document.documentElement.getAttribute('data-theme') || 'light';
            const next = current === 'dark' ? 'light' : 'dark';
            document.documentElement.setAttribute('data-theme', next);
            localStorage.setItem('neura-theme', next);
        });
    }

    // ── Drag-and-drop upload zone ─────────────────────────────────────────────
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('nii_files');
    const fileList  = document.getElementById('file-list');

    if (dropZone && fileInput) {
        dropZone.addEventListener('dragover', function (e) {
            e.preventDefault();
            dropZone.classList.add('drag-over');
        });

        dropZone.addEventListener('dragleave', function (e) {
            if (!dropZone.contains(e.relatedTarget)) {
                dropZone.classList.remove('drag-over');
            }
        });

        dropZone.addEventListener('drop', function (e) {
            e.preventDefault();
            dropZone.classList.remove('drag-over');
            const dropped = Array.from(e.dataTransfer.files || []);
            if (!dropped.length) return;
            const valid = dropped.filter(function (f) { return /\.nii\.gz$/i.test(f.name); });
            if (valid.length < dropped.length) {
                flashDropError(valid.length
                    ? 'Some files skipped. Only .nii.gz files are accepted'
                    : 'Only .nii.gz files are accepted');
            }
            if (!valid.length) return;
            try {
                const dt = new DataTransfer();
                valid.forEach(function (f) { dt.items.add(f); });
                fileInput.files = dt.files;
            } catch (err) {
                fileInput.files = e.dataTransfer.files;
            }
            renderFileChips(fileInput.files);
        });

        fileInput.addEventListener('change', function () {
            renderFileChips(fileInput.files);
        });
    }

    // Tick the modality checklist as matching files are chosen
    function updateChecklist(files) {
        const list = document.getElementById('modality-checklist');
        if (!list) return;
        const names = Array.from(files).map(function (f) { return f.name.toLowerCase(); });
        list.querySelectorAll('[data-modality]').forEach(function (li) {
            const key = li.dataset.modality;
            const found = names.some(function (n) { return n.endsWith('_' + key + '.nii.gz'); });
            li.classList.toggle('found', found);
        });
    }

    function renderFileChips(files) {
        updateChecklist(files);
        if (!fileList) return;
        fileList.innerHTML = '';
        Array.from(files).forEach(function (f) {
            const chip = document.createElement('span');
            const isSeg = f.name.includes('_seg.');
            chip.className = 'file-chip ' + (isSeg ? 'file-chip-seg' : 'file-chip-ok');
            chip.textContent = f.name.replace(/\.nii\.gz$/, '');
            fileList.appendChild(chip);
        });
    }

    // Briefly show an error message on the drop zone, then restore it
    function flashDropError(msg) {
        if (!dropZone) return;
        const titleEl = dropZone.querySelector('.drop-zone-title');
        if (!titleEl) return;
        if (!dropZone.dataset.titleOriginal) {
            dropZone.dataset.titleOriginal = titleEl.textContent;
        }
        titleEl.textContent = msg;
        dropZone.classList.add('drop-error');
        clearTimeout(flashDropError._timer);
        flashDropError._timer = setTimeout(function () {
            dropZone.classList.remove('drop-error');
            titleEl.textContent = dropZone.dataset.titleOriginal;
        }, 2800);
    }

    // ── Loading overlay ───────────────────────────────────────────────────────
    const overlay = document.getElementById('loading-overlay');
    const pill    = document.getElementById('loading-pill');
    const sub     = document.getElementById('loading-sub');

    // The wait-time text lives on each <option> as data-wait, so the overlay
    // can never drift out of sync with the model dropdown.
    function showOverlay(control) {
        if (!overlay) return;
        let label = '', wait = '';
        if (control && control.options) {
            const opt = control.options[control.selectedIndex];
            if (opt) { label = opt.textContent.trim(); wait = opt.dataset.wait || ''; }
        } else if (control) {
            const name = control.closest('.model-option');
            label = name ? (name.querySelector('.model-option-name') || name).textContent.trim() : '';
            wait = control.dataset.wait || '';
        }
        if (pill && label) pill.textContent = label;
        if (sub && wait) sub.textContent = wait;
        overlay.setAttribute('aria-hidden', 'false');
        overlay.classList.add('visible');
        overlay.focus();
    }

    ['upload-form', 'demo-form'].forEach(function (id) {
        const form = document.getElementById(id);
        if (!form) return;
        form.addEventListener('submit', function () {
            const sel = form.querySelector('select[name="model_choice"]') ||
                        form.querySelector('input[name="model_choice"]:checked');
            showOverlay(sel);

            // Disable submit button to prevent a double submit
            const btn = form.querySelector('button[type="submit"]');
            if (btn) {
                btn.disabled = true;
                btn.style.opacity = '0.6';
                btn.classList.add('js-disabled');
            }
        });
    });

    // Keep keyboard focus inside the overlay while inference is running
    document.addEventListener('keydown', function (e) {
        if (e.key === 'Tab' && overlay && overlay.classList.contains('visible')) {
            e.preventDefault();
        }
    });

    // Restore button state and hide the overlay when the page is restored
    // from the back/forward cache
    window.addEventListener('pageshow', function (e) {
        if (!e.persisted) return;
        document.querySelectorAll('button.js-disabled').forEach(function (b) {
            b.disabled = false;
            b.style.opacity = '';
            b.classList.remove('js-disabled');
        });
        if (overlay) {
            overlay.classList.remove('visible');
            overlay.setAttribute('aria-hidden', 'true');
        }
    });

    // ── Highlight the active navigation link ──────────────────────────────────
    (function () {
        const here = window.location.pathname.replace(/\/+$/, '') || '/';
        document.querySelectorAll('.nav-links a').forEach(function (a) {
            const linkPath = a.pathname.replace(/\/+$/, '') || '/';
            if (linkPath === here) {
                a.classList.add('active');
                a.setAttribute('aria-current', 'page');
            }
        });
    })();

    // ── Auto-dismiss flash messages after 6 s ─────────────────────────────────
    document.querySelectorAll('.alert').forEach(function (el) {
        setTimeout(function () {
            el.style.transition = 'opacity 0.5s';
            el.style.opacity = '0';
            setTimeout(function () { el.remove(); }, 500);
        }, 6000);
    });

});
