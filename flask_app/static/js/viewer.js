/*
 * viewer.js: interactive 3D viewer for one case, built on NiiVue (BSD-2).
 *
 * Markup contract (see templates/_viewer.html):
 *   <section class="viewer" data-case="<upload id>" data-focus="x,y,z">
 *     [data-view]    buttons: axial | coronal | sagittal | multi | render
 *     [data-scan]    select of available scans
 *     [data-overlay] radio inputs, value = mask file name or "" for none
 *     [data-label]   checkboxes, value = 1 (NCR) | 2 (ED) | 3 (ET)
 *     [data-opacity] range input 0..100
 *     canvas.viewer-canvas, .viewer-readout
 *
 * Falls back to the static preview images when WebGL2 is unavailable.
 */
(function () {
    'use strict';

    var LABELS = {
        1: { name: 'Necrotic core', rgb: [33, 150, 243] },
        2: { name: 'Edema', rgb: [76, 175, 80] },
        3: { name: 'Enhancing tumor', rgb: [244, 67, 54] }
    };

    function supportsWebGL2() {
        try { return !!document.createElement('canvas').getContext('webgl2'); }
        catch (e) { return false; }
    }

    function init(root) {
        var fallback = root.querySelector('.viewer-fallback');
        if (!window.niivue || !supportsWebGL2()) {
            root.classList.add('viewer-unavailable');
            if (fallback) fallback.hidden = false;
            return;
        }
        var nvlib = window.niivue;
        var caseId = root.dataset.case;
        var canvas = root.querySelector('canvas.viewer-canvas');
        var readout = root.querySelector('.viewer-readout');
        var status = root.querySelector('.viewer-status');
        var scanSel = root.querySelector('[data-scan]');
        var opacityIn = root.querySelector('[data-opacity]');
        var focus = (root.dataset.focus || '').split(',').map(Number);

        var state = {
            scan: scanSel ? scanSel.value : 'flair',
            overlay: (root.querySelector('[data-overlay]:checked') || {}).value || '',
            shown: { 1: true, 2: true, 3: true },
            opacity: opacityIn ? Number(opacityIn.value) / 100 : 0.55
        };

        var dark = getComputedStyle(root).getPropertyValue('--viewer-bg').trim() || '#000000';
        var nv = new nvlib.Niivue({
            backColor: hexToRgba(dark),
            crosshairColor: [1, 1, 1, 0.55],
            crosshairWidth: 1,
            show3Dcrosshair: true,
            isColorbar: false,
            isOrientCube: false,
            multiplanarForceRender: true,
            multiplanarLayout: 2,
            dragAndDropEnabled: false,
            isResizeCanvas: true
        });

        function url(name) { return '/case/' + caseId + '/' + name + '.nii.gz'; }

        function lut() {
            var R = [0], G = [0], B = [0], A = [0], I = [0], names = [''];
            [1, 2, 3].forEach(function (k) {
                R.push(LABELS[k].rgb[0]); G.push(LABELS[k].rgb[1]); B.push(LABELS[k].rgb[2]);
                A.push(state.shown[k] ? 255 : 0); I.push(k); names.push(LABELS[k].name);
            });
            return { R: R, G: G, B: B, A: A, I: I, labels: names };
        }

        function applyOverlayStyle() {
            if (nv.volumes.length < 2) return;
            nv.volumes[1].setColormapLabel(lut());
            nv.setOpacity(1, state.opacity);
            nv.updateGLVolume();
        }

        function setStatus(text) { if (status) status.textContent = text; }

        function load() {
            var vols = [{ url: url(state.scan), colormap: 'gray' }];
            if (state.overlay) vols.push({ url: url(state.overlay), opacity: state.opacity });
            setStatus('Loading scan...');
            return nv.loadVolumes(vols).then(function () {
                applyOverlayStyle();
                if (focus.length === 3 && !focus.some(isNaN)) {
                    nv.scene.crosshairPos = nv.vox2frac(fileToRasVoxel(nv.volumes[0], focus));
                    nv.drawScene();
                }
                setStatus('');
            }).catch(function (err) {
                setStatus('The viewer could not load this case: ' + err);
                if (fallback) fallback.hidden = false;
            });
        }

        nv.onLocationChange = function (loc) {
            if (!readout || !loc || !loc.vox) return;
            var v = loc.vox.map(function (x) { return Math.round(x); });
            var label = '';
            if (nv.volumes.length > 1 && loc.values && loc.values[1]) {
                var k = Math.round(loc.values[1].value);
                label = k > 0 && LABELS[k] ? '  |  ' + LABELS[k].name : '  |  no tumor';
            }
            readout.textContent = 'Voxel ' + v.join(', ') + label;
        };

        root.querySelectorAll('[data-view]').forEach(function (btn) {
            btn.addEventListener('click', function () {
                var t = { axial: 0, coronal: 1, sagittal: 2, multi: 3, render: 4 }[btn.dataset.view];
                nv.setSliceType(t);
                root.querySelectorAll('[data-view]').forEach(function (b) {
                    b.setAttribute('aria-pressed', String(b === btn));
                });
            });
        });
        if (scanSel) scanSel.addEventListener('change', function () { state.scan = scanSel.value; load(); });
        root.querySelectorAll('[data-overlay]').forEach(function (r) {
            r.addEventListener('change', function () { if (r.checked) { state.overlay = r.value; load(); } });
        });
        root.querySelectorAll('[data-label]').forEach(function (c) {
            c.addEventListener('change', function () { state.shown[c.value] = c.checked; applyOverlayStyle(); });
        });
        if (opacityIn) opacityIn.addEventListener('input', function () {
            state.opacity = Number(opacityIn.value) / 100; applyOverlayStyle();
        });

        var initialView = root.dataset.view || 'multi';
        root.querySelectorAll('[data-view]').forEach(function (b) {
            b.setAttribute('aria-pressed', String(b.dataset.view === initialView));
        });
        nv.attachToCanvas(canvas).then(function () {
            nv.setSliceType({ axial: 0, coronal: 1, sagittal: 2, multi: 3, render: 4 }[initialView]);
            nv.setInterpolation(false);
            nv.setScale(1.6);   // fill the frame in the 3D view
            return load();
        });
        root.niivue = nv;
    }

    // The server reports voxels in the file's own index order; NiiVue works in
    // RAS-reoriented voxel space. permRAS[i] = +/-(file axis + 1) for RAS axis i.
    function fileToRasVoxel(vol, v) {
        if (!vol || !vol.permRAS) return v;
        return [0, 1, 2].map(function (i) {
            var p = vol.permRAS[i], ax = Math.abs(p) - 1;
            return p > 0 ? v[ax] : vol.dims[ax + 1] - 1 - v[ax];
        });
    }

    function hexToRgba(hex) {
        var m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex);
        if (!m) return [0, 0, 0, 1];
        return [parseInt(m[1], 16) / 255, parseInt(m[2], 16) / 255, parseInt(m[3], 16) / 255, 1];
    }

    document.addEventListener('DOMContentLoaded', function () {
        document.querySelectorAll('.viewer[data-case]').forEach(init);
    });
})();
