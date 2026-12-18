/* Client logic for RF-DETR Lung Opacity Web Demo (Detection, DICOM, GT Eval, Dashboard) */
(() => {
  const MODE_ORDER = ["baseline", "ssl", "supervised"];
  const MODE_COLORS = {
    baseline: "#38BDF8",
    ssl: "#10B981",
    supervised: "#F59E0B",
  };
  const MODE_TITLES = {
    baseline: "Baseline (DINOv2 COCO)",
    ssl: "Continual SSL (DINOv2-CXR)",
    supervised: "Supervised (ImageNet ViT-S/16)",
  };

  const state = {
    status: null,
    samples: [],
    selectedFile: null,
    selectedSampleId: null,
    useDicomSample: false,
    fraction: 100,
    modes: "baseline,ssl,supervised",
    confThreshold: 0.30,
    useOptimalThr: false,
    enhanceContrast: false,
    showGt: true,
    lastResponse: null,
    activeImageObj: null,
    gtDrawnBoxes: [], // array of [x1, y1, x2, y2] in original image pixel coords
    experiments: null,
    dashMetric: "rsna_official_test",
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function showAlert(msg, kind = "info") {
    const box = $("#alert-box");
    if (!msg) {
      box.className = "alert-banner hidden";
      box.textContent = "";
      return;
    }
    box.className = `alert-banner ${kind}`;
    box.innerHTML = msg;
  }

  function formatSource(src) {
    if (src === "live_gpu") return "Inferensi Langsung (GPU CUDA)";
    if (src === "live_cpu") return "Inferensi Langsung (CPU)";
    if (src === "recorded_rsna_eval") return "Evaluasi RSNA Terverifikasi";
    return "Menunggu Bobot .pth Lokal";
  }

  /* =========================================================================
   * Tab Navigation
   * ====================================================================== */
  function switchTab(tabName) {
    $$(".nav-tab").forEach((b) => {
      const on = b.dataset.tab === tabName;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    $$(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
    if (tabName === "evaluate") {
      renderGtDrawCanvas();
    } else if (tabName === "dashboard" && !state.experiments) {
      loadExperiments();
    }
  }

  $$(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  /* =========================================================================
   * Initial Status & Samples Load
   * ====================================================================== */
  async function initApp() {
    try {
      const [stRes, smpRes] = await Promise.all([fetch("/api/status"), fetch("/api/samples")]);
      state.status = await stRes.json();
      const smpJson = await smpRes.json();
      state.samples = smpJson.samples || [];

      const pill = $("#runtime-pill");
      if (state.status.live_inference_ready) {
        pill.className = "status-pill live";
        pill.textContent = state.status.cuda_available
          ? `Live GPU · ${state.status.gpu_name}`
          : "Live CPU Inference Ready";
      } else {
        pill.className = "status-pill cache";
        pill.textContent = "Mode Demo RSNA + DICOM";
      }

      renderSamples();
      // Auto-load Case 1 so the workstation displays live data immediately on open
      if (state.samples.length > 0) {
        await selectSample(state.samples[0].id, false);
      }

      // Optional URL query deep-link (?tab=evaluate&autorun=1 or ?tab=dashboard)
      const params = new URLSearchParams(window.location.search);
      const qTab = params.get("tab");
      if (qTab && ["detect", "evaluate", "dashboard"].includes(qTab)) {
        switchTab(qTab);
        if (qTab === "evaluate" && params.get("autorun") === "1") {
          await runEvaluation();
        }
      }
    } catch (err) {
      showAlert(`Gagal terhubung ke server lokal: ${err.message}`, "error");
    }
  }

  function renderSamples() {
    const list = $("#sample-list");
    list.innerHTML = "";
    state.samples.forEach((s) => {
      const card = document.createElement("div");
      card.className = `sample-card${state.selectedSampleId === s.id ? " selected" : ""}`;
      card.dataset.sid = s.id;
      const clsTag = s.target === 1
        ? `<span class="tag-pos">Positif (${s.gt_boxes_xyxy.length} GT)</span>`
        : `<span class="tag-neg">Negatif (0 GT)</span>`;
      card.innerHTML = `
        <div class="sample-top">
          <img class="sample-thumb" src="/api/samples/${s.id}/preview" alt="${s.title}" loading="lazy" />
          <div class="sample-meta">
            <div class="sample-title" title="${s.title}">${s.title}</div>
            <div class="sample-sub">${clsTag}<span>${s.split.toUpperCase()}</span></div>
          </div>
        </div>
        <div class="sample-actions">
          <button type="button" class="mini-btn btn-load-png">Muat PNG</button>
          <button type="button" class="mini-btn btn-load-dcm">Uji .DCM</button>
          <a class="mini-btn" href="/api/samples/${s.id}/dicom" download="${s.dicom_file}">Unduh .DCM</a>
        </div>
      `;
      card.querySelector(".sample-top").addEventListener("click", () => selectSample(s.id, false));
      card.querySelector(".btn-load-png").addEventListener("click", () => selectSample(s.id, false));
      card.querySelector(".btn-load-dcm").addEventListener("click", () => selectSample(s.id, true));
      list.appendChild(card);
    });
  }

  function resetEvaluationPanel(note = "Tekan <strong>Hitung Metrik RSNA Official &amp; IoU</strong> untuk mengevaluasi citra aktif terhadap anotasi <em>ground truth</em>.") {
    $("#eval-case-pill").textContent = "Belum dievaluasi";
    $("#eval-cards").innerHTML = `<div class="eval-placeholder">${note}</div>`;
    $("#eval-tbody").innerHTML = `<tr><td colspan="11" class="muted-center">Belum ada hasil evaluasi untuk citra/pengaturan saat ini.</td></tr>`;
  }

  async function selectSample(sampleId, asDicom = false) {
    state.selectedFile = null;
    state.selectedSampleId = sampleId;
    state.useDicomSample = asDicom;
    $("#file-input").value = "";
    resetEvaluationPanel("Citra kasus berubah — tekan <strong>Hitung Metrik RSNA Official &amp; IoU</strong> untuk menghitung skor terbaru.");

    const smp = state.samples.find((x) => x.id === sampleId);
    if (smp) {
      $("#active-file-bar").classList.remove("hidden");
      $("#active-file-badge").textContent = asDicom ? "DICOM" : "PNG";
      $("#active-file-name").textContent = asDicom ? smp.dicom_file : `${smp.patient_id}.png`;
      // Pre-populate Tab 2 GT boxes with sample GT
      state.gtDrawnBoxes = (smp.gt_boxes_xyxy || []).map((b) => [...b]);
      syncTextareaFromDrawnBoxes();
    }
    $$(".sample-card").forEach((c) => c.classList.toggle("selected", c.dataset.sid === sampleId));
    await runDetection();
  }

  function selectUploadedFile(file) {
    if (!file) return;
    state.selectedFile = file;
    state.selectedSampleId = null;
    state.useDicomSample = false;
    $$(".sample-card").forEach((c) => c.classList.remove("selected"));
    resetEvaluationPanel("Citra baru diunggah — gambar/isi kotak GT lalu tekan <strong>Hitung Metrik RSNA Official &amp; IoU</strong>.");

    const ext = (file.name.split(".").pop() || "IMG").toUpperCase();
    $("#active-file-bar").classList.remove("hidden");
    $("#active-file-badge").textContent = ext === "DCM" || ext === "DICOM" ? "DICOM" : ext;
    $("#active-file-name").textContent = file.name;
    state.gtDrawnBoxes = [];
    syncTextareaFromDrawnBoxes();
    runDetection();
  }

  /* =========================================================================
   * Dropzone & Control Listeners
   * ====================================================================== */
  const dropzone = $("#dropzone");
  const fileInput = $("#file-input");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) selectUploadedFile(e.target.files[0]);
  });
  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) selectUploadedFile(f);
  });

  $("#btn-clear-file").addEventListener("click", () => {
    state.selectedFile = null;
    state.selectedSampleId = null;
    state.lastResponse = null;
    state.activeImageObj = null;
    $("#file-input").value = "";
    $("#active-file-bar").classList.add("hidden");
    $$(".sample-card").forEach((c) => c.classList.remove("selected"));
    $("#viewer-grid").innerHTML = `<div class="empty-stage card"><p class="empty-title">Citra Dikosongkan</p><p class="empty-desc">Unggah berkas baru atau pilih salah satu kasus RSNA.</p></div>`;
    $("#det-table-card").classList.add("hidden");
    $("#btn-export-png").disabled = true;
    $("#btn-export-json").disabled = true;
    resetEvaluationPanel();
    showAlert("");
  });

  $$("#fraction-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#fraction-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.fraction = parseInt(btn.dataset.frac, 10);
      resetEvaluationPanel("Fraksi diubah — tekan <strong>Hitung Metrik RSNA Official &amp; IoU</strong> untuk menghitung ulang.");
      if (state.selectedFile || state.selectedSampleId) runDetection();
    });
  });

  $("#mode-select").addEventListener("change", (e) => {
    state.modes = e.target.value;
    if (state.selectedFile || state.selectedSampleId) runDetection();
  });

  $("#conf-slider").addEventListener("input", (e) => {
    state.confThreshold = parseFloat(e.target.value);
    $("#conf-value").textContent = state.confThreshold.toFixed(2);
    state.useOptimalThr = false;
    $("#chk-optimal-thr").checked = false;
    resetEvaluationPanel("Ambang confidence berubah — tekan <strong>Hitung Metrik RSNA Official &amp; IoU</strong> untuk menghitung ulang.");
    // Live client-side refiltering when response is already loaded!
    if (state.lastResponse) {
      applyLocalThresholdAndRedraw();
    }
  });

  $("#chk-optimal-thr").addEventListener("change", (e) => {
    state.useOptimalThr = e.target.checked;
    resetEvaluationPanel("Pengaturan ambang berubah — tekan <strong>Hitung Metrik RSNA Official &amp; IoU</strong> untuk menghitung ulang.");
    if (state.lastResponse) {
      applyLocalThresholdAndRedraw();
    }
  });

  $("#chk-enhance").addEventListener("change", (e) => {
    state.enhanceContrast = e.target.checked;
    if (state.selectedFile || state.selectedSampleId) runDetection();
  });

  $("#chk-show-gt").addEventListener("change", (e) => {
    state.showGt = e.target.checked;
    if (state.lastResponse) renderViewerCards(state.lastResponse);
  });

  $("#btn-run-detect").addEventListener("click", () => runDetection());

  /* =========================================================================
   * Detection API Call & Canvas Rendering
   * ====================================================================== */
  function buildImageFormData() {
    const fd = new FormData();
    if (state.selectedFile) {
      fd.append("file", state.selectedFile);
    } else if (state.selectedSampleId) {
      fd.append("sample_id", state.selectedSampleId);
      fd.append("use_dicom_sample", state.useDicomSample ? "1" : "0");
    }
    fd.append("fraction", String(state.fraction));
    fd.append("modes", state.modes);
    fd.append("conf_threshold", state.confThreshold.toFixed(3));
    fd.append("use_optimal_thresholds", state.useOptimalThr ? "1" : "0");
    fd.append("enhance_contrast", state.enhanceContrast ? "1" : "0");
    return fd;
  }

  async function runDetection() {
    if (!state.selectedFile && !state.selectedSampleId) {
      showAlert("Silakan unggah berkas CXR atau pilih kasus sampel terlebih dahulu.", "warn");
      return;
    }
    const btn = $("#btn-run-detect");
    btn.disabled = true;
    btn.textContent = "Memproses...";
    showAlert("");

    try {
      const res = await fetch("/api/predict", { method: "POST", body: buildImageFormData() });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Gagal menjalankan deteksi.");

      state.lastResponse = data;
      // Load image object once for crisp canvas rendering
      const img = new Image();
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = reject;
        img.src = data.image_data_url;
      });
      state.activeImageObj = img;

      // Sync GT boxes if matched sample and user hasn't customized
      if (data.matched_gt_boxes && state.gtDrawnBoxes.length === 0) {
        state.gtDrawnBoxes = data.matched_gt_boxes.map((b) => [...b]);
        syncTextareaFromDrawnBoxes();
      }

      updateMetadataStrip(data);
      renderViewerCards(data);
      renderDetectionTable(data);
      renderGtDrawCanvas();

      $("#btn-export-png").disabled = false;
      $("#btn-export-json").disabled = false;

      if (data.checkpoint_required) {
        const missingPkg = state.status && (!state.status.torch_available || !state.status.rfdetr_available);
        const reasonDetail = missingPkg
          ? "Pustaka inferensi <code>torch</code> / <code>rfdetr</code> belum terpasang pada lingkungan Python yang menjalankan server ini, dan/atau bobot <code>checkpoint_best_rsna.pth</code> belum diletakkan di <code>models/frac" + state.fraction + "/{baseline,ssl,supervised}/</code>."
          : "Bobot terlatih <code>checkpoint_best_rsna.pth</code> untuk fraksi " + state.fraction + "% belum ditemukan pada folder <code>models/frac" + state.fraction + "/{baseline,ssl,supervised}/</code>.";
        showAlert(
          "<strong>Citra &amp; metadata berhasil dibaca, tetapi inferensi langsung belum aktif.</strong> " +
          reasonDetail +
          " Lihat panduan pemasangan di <code>app/README.md</code> agar model terlatih berjalan langsung pada GPU RTX 3050.",
          "warn"
        );
      } else if (data.metadata?.format === "DICOM") {
        showAlert(
          `Berkas <strong>DICOM rumah sakit</strong> berhasil didekode (${data.metadata.modality} · proyeksi ${data.metadata.view_position} · ${data.metadata.photometric} · parser <code>${data.metadata.parser}</code>).`,
          "info"
        );
      }
    } catch (err) {
      showAlert(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Jalankan Deteksi";
    }
  }

  function applyLocalThresholdAndRedraw() {
    if (!state.lastResponse) return;
    Object.values(state.lastResponse.results).forEach((mres) => {
      const thr = state.useOptimalThr ? mres.optimal_valid_conf : state.confThreshold;
      mres.conf_threshold = thr;
      mres.boxes = (mres.all_candidates || []).filter((b) => b.score >= thr);
      mres.num_detections = mres.boxes.length;
    });
    renderViewerCards(state.lastResponse);
    renderDetectionTable(state.lastResponse);
  }

  function updateMetadataStrip(data) {
    const m = data.metadata || {};
    $("#m-file").textContent = m.filename || "-";
    $("#m-fmt").textContent = `${m.format || "-"} (${m.parser || "-"})`;
    $("#m-dim").textContent = `${data.width} × ${data.height} px`;
    $("#m-mod").textContent = `${m.modality || "-"} · ${m.view_position || "-"}`;
    const patBits = [m.patient_sex !== "-" ? m.patient_sex : null, m.patient_age !== "-" ? m.patient_age : null].filter(Boolean).join(" / ");
    $("#m-pat").textContent = `${patBits || "Anonim"} · ${m.photometric || "-"}`;
    const firstMode = Object.values(data.results || {})[0];
    $("#m-src").textContent = firstMode ? formatSource(firstMode.source) : "-";
  }

  function drawAnnotatedCanvas(canvas, imgObj, boxes, gtBoxes, color, origW, origH, targetSize = 512) {
    canvas.width = targetSize;
    canvas.height = targetSize;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#090E1A";
    ctx.fillRect(0, 0, targetSize, targetSize);

    const scale = Math.min(targetSize / origW, targetSize / origH);
    const drawW = origW * scale;
    const drawH = origH * scale;
    const offX = (targetSize - drawW) / 2;
    const offY = (targetSize - drawH) / 2;
    ctx.drawImage(imgObj, offX, offY, drawW, drawH);

    // Draw GT boxes (dashed rose)
    if (gtBoxes && gtBoxes.length > 0) {
      ctx.save();
      ctx.strokeStyle = "#F43F5E";
      ctx.lineWidth = Math.max(2, targetSize / 210);
      ctx.setLineDash([7, 5]);
      gtBoxes.forEach((gb) => {
        const x = offX + gb[0] * scale;
        const y = offY + gb[1] * scale;
        const w = (gb[2] - gb[0]) * scale;
        const h = (gb[3] - gb[1]) * scale;
        ctx.strokeRect(x, y, w, h);
        ctx.setLineDash([]);
        ctx.fillStyle = "#F43F5E";
        ctx.fillRect(x, Math.max(0, y - 18), 32, 18);
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "bold 11px Segoe UI, sans-serif";
        ctx.fillText("GT", x + 7, Math.max(13, y - 5));
        ctx.setLineDash([7, 5]);
      });
      ctx.restore();
    }

    // Draw prediction boxes
    boxes.forEach((b) => {
      const x = offX + b.x1 * scale;
      const y = offY + b.y1 * scale;
      const w = (b.x2 - b.x1) * scale;
      const h = (b.y2 - b.y1) * scale;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2.5, targetSize / 180);
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = `${color}22`;
      ctx.fillRect(x, y, w, h);

      const tag = `Opasitas ${(b.score * 100).toFixed(0)}%`;
      ctx.font = `bold ${Math.max(11, Math.round(targetSize / 42))}px Segoe UI, sans-serif`;
      const tw = ctx.measureText(tag).width + 12;
      const th = 20;
      const ly = y >= th ? y - th : y + 2;
      ctx.fillStyle = color;
      ctx.fillRect(x, ly, tw, th);
      ctx.fillStyle = "#090E1A";
      ctx.fillText(tag, x + 6, ly + 14);
      ctx.restore();
    });
  }

  function renderViewerCards(data) {
    const grid = $("#viewer-grid");
    const keys = MODE_ORDER.filter((m) => data.results[m]);
    grid.className = `viewer-grid ${keys.length === 1 ? "cols-1" : "cols-3"}`;
    grid.innerHTML = "";

    const gtToDraw = state.showGt ? (data.matched_gt_boxes || []) : [];

    keys.forEach((mode) => {
      const mres = data.results[mode];
      const color = MODE_COLORS[mode] || "#38BDF8";
      const card = document.createElement("article");
      card.className = "model-card";

      const badgeCls = mres.num_detections > 0 ? "found" : "clean";
      const badgeTxt = mres.num_detections > 0 ? `${mres.num_detections} Opasitas` : "Negatif (0)";

      card.innerHTML = `
        <div class="model-card-head">
          <div class="model-title-wrap">
            <span class="model-dot" style="background:${color}"></span>
            <span class="model-title">${MODE_TITLES[mode]}</span>
          </div>
          <span class="count-pill ${badgeCls}">${badgeTxt}</span>
        </div>
        <div class="xray-box" title="Klik untuk memperbesar">
          <canvas></canvas>
        </div>
        <div class="model-card-foot">
          <span>Ambang: <strong>${mres.conf_threshold.toFixed(2)}</strong> · Maks: <strong>${mres.max_confidence.toFixed(2)}</strong></span>
          <span>${mres.latency_ms > 0 ? `${mres.latency_ms.toFixed(0)} ms` : "Offline"}</span>
        </div>
      `;

      const cv = card.querySelector("canvas");
      drawAnnotatedCanvas(cv, state.activeImageObj, mres.boxes, gtToDraw, color, data.width, data.height, 512);

      card.querySelector(".xray-box").addEventListener("click", () => {
        $("#zoom-title").textContent = `${MODE_TITLES[mode]} · Fraksi ${data.fraction}% · Conf >= ${mres.conf_threshold.toFixed(2)}`;
        drawAnnotatedCanvas($("#zoom-canvas"), state.activeImageObj, mres.boxes, gtToDraw, color, data.width, data.height, 760);
        $("#zoom-modal").classList.remove("hidden");
      });

      grid.appendChild(card);
    });
  }

  function renderDetectionTable(data) {
    const tbody = $("#det-tbody");
    tbody.innerHTML = "";
    let total = 0;

    MODE_ORDER.filter((m) => data.results[m]).forEach((mode) => {
      const mres = data.results[mode];
      if (mres.boxes.length === 0) {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td><strong>${MODE_TITLES[mode]}</strong></td>
          <td>${formatSource(mres.source)}</td>
          <td class="mono">${mres.conf_threshold.toFixed(2)}</td>
          <td colspan="4" style="color:#64748b">Tidak ada deteksi di atas ambang (maks. skor kandidat: ${mres.max_confidence.toFixed(4)})</td>
        `;
        tbody.appendChild(tr);
      } else {
        mres.boxes.forEach((b) => {
          total += 1;
          const tr = document.createElement("tr");
          tr.innerHTML = `
            <td><strong>${MODE_TITLES[mode]}</strong></td>
            <td>${formatSource(mres.source)}</td>
            <td class="mono">${mres.conf_threshold.toFixed(2)}</td>
            <td>${b.label}</td>
            <td class="mono"><strong>${b.score.toFixed(4)}</strong></td>
            <td class="mono">(${b.x1.toFixed(1)}, ${b.y1.toFixed(1)}, ${b.x2.toFixed(1)}, ${b.y2.toFixed(1)})</td>
            <td class="mono">${b.w.toFixed(1)} × ${b.h.toFixed(1)} px</td>
          `;
          tbody.appendChild(tr);
        });
      }
    });

    $("#det-summary-pill").textContent = `${total} total kotak deteksi`;
    $("#det-table-card").classList.remove("hidden");
  }

  /* =========================================================================
   * Export PNG & JSON
   * ====================================================================== */
  $("#btn-export-png").addEventListener("click", async () => {
    if (!state.selectedFile && !state.selectedSampleId) return;
    const fd = buildImageFormData();
    fd.append("show_gt", state.showGt ? "1" : "0");
    if (state.gtDrawnBoxes.length > 0) {
      fd.append("gt_boxes", JSON.stringify(state.gtDrawnBoxes));
      fd.append("gt_format", "xyxy");
    }
    const res = await fetch("/api/export_png", { method: "POST", body: fd });
    if (!res.ok) {
      showAlert("Gagal mengekspor gambar PNG perbandingan.", "error");
      return;
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `rfdetr_komparasi_frac${state.fraction}.png`;
    a.click();
    URL.revokeObjectURL(url);
  });

  $("#btn-export-json").addEventListener("click", () => {
    if (!state.lastResponse) return;
    const clean = { ...state.lastResponse };
    delete clean.image_data_url;
    const blob = new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `rfdetr_hasil_frac${state.fraction}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  /* Modal close */
  function closeModal() { $("#zoom-modal").classList.add("hidden"); }
  $("#btn-close-zoom").addEventListener("click", closeModal);
  $(".modal-backdrop").addEventListener("click", closeModal);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });

  /* =========================================================================
   * Tab 2: Interactive GT Canvas & RSNA Quantitative Evaluation
   * ====================================================================== */
  const gtCanvas = $("#gt-draw-canvas");
  let drawing = false;
  let dragStart = null;
  let dragCurrent = null;

  function syncTextareaFromDrawnBoxes() {
    const fmt = $("#gt-format").value;
    const lines = state.gtDrawnBoxes.map((b) => {
      if (fmt === "xyxy") return `${b[0].toFixed(1)}, ${b[1].toFixed(1)}, ${b[2].toFixed(1)}, ${b[3].toFixed(1)}`;
      return `${b[0].toFixed(1)}, ${b[1].toFixed(1)}, ${(b[2] - b[0]).toFixed(1)}, ${(b[3] - b[1]).toFixed(1)}`;
    });
    $("#gt-textarea").value = lines.join("\n");
  }

  function renderGtDrawCanvas() {
    const ctx = gtCanvas.getContext("2d");
    const size = 512;
    gtCanvas.width = size;
    gtCanvas.height = size;
    ctx.fillStyle = "#090E1A";
    ctx.fillRect(0, 0, size, size);

    if (!state.activeImageObj || !state.lastResponse) {
      ctx.fillStyle = "#94A3B8";
      ctx.font = "14px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Pilih atau unggah citra CXR di Tab 1 terlebih dahulu", size / 2, size / 2);
      return;
    }

    const origW = state.lastResponse.width;
    const origH = state.lastResponse.height;
    const scale = Math.min(size / origW, size / origH);
    const drawW = origW * scale;
    const drawH = origH * scale;
    const offX = (size - drawW) / 2;
    const offY = (size - drawH) / 2;
    ctx.drawImage(state.activeImageObj, offX, offY, drawW, drawH);

    // Draw saved GT boxes
    ctx.strokeStyle = "#F43F5E";
    ctx.lineWidth = 2.5;
    state.gtDrawnBoxes.forEach((b, i) => {
      const x = offX + b[0] * scale;
      const y = offY + b[1] * scale;
      const w = (b[2] - b[0]) * scale;
      const h = (b[3] - b[1]) * scale;
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = "rgba(244, 63, 94, 0.16)";
      ctx.fillRect(x, y, w, h);
      ctx.fillStyle = "#F43F5E";
      ctx.fillRect(x, Math.max(0, y - 18), 44, 18);
      ctx.fillStyle = "#FFFFFF";
      ctx.font = "bold 11px Segoe UI, sans-serif";
      ctx.fillText(`GT ${i + 1}`, x + 7, Math.max(13, y - 5));
    });

    if (drawing && dragStart && dragCurrent) {
      ctx.save();
      ctx.strokeStyle = "#38BDF8";
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 2;
      ctx.strokeRect(
        Math.min(dragStart.cx, dragCurrent.cx),
        Math.min(dragStart.cy, dragCurrent.cy),
        Math.abs(dragCurrent.cx - dragStart.cx),
        Math.abs(dragCurrent.cy - dragStart.cy)
      );
      ctx.restore();
    }
  }

  function canvasEventToCoords(e) {
    const rect = gtCanvas.getBoundingClientRect();
    const cx = ((e.clientX - rect.left) / rect.width) * gtCanvas.width;
    const cy = ((e.clientY - rect.top) / rect.height) * gtCanvas.height;
    return { cx, cy };
  }

  gtCanvas.addEventListener("mousedown", (e) => {
    if (!state.lastResponse) return;
    drawing = true;
    dragStart = canvasEventToCoords(e);
    dragCurrent = dragStart;
  });
  gtCanvas.addEventListener("mousemove", (e) => {
    if (!drawing) return;
    dragCurrent = canvasEventToCoords(e);
    renderGtDrawCanvas();
  });
  window.addEventListener("mouseup", () => {
    if (!drawing || !dragStart || !dragCurrent || !state.lastResponse) return;
    drawing = false;
    const size = gtCanvas.width;
    const origW = state.lastResponse.width;
    const origH = state.lastResponse.height;
    const scale = Math.min(size / origW, size / origH);
    const offX = (size - origW * scale) / 2;
    const offY = (size - origH * scale) / 2;

    const x1 = Math.max(0, Math.min(origW, (Math.min(dragStart.cx, dragCurrent.cx) - offX) / scale));
    const y1 = Math.max(0, Math.min(origH, (Math.min(dragStart.cy, dragCurrent.cy) - offY) / scale));
    const x2 = Math.max(0, Math.min(origW, (Math.max(dragStart.cx, dragCurrent.cx) - offX) / scale));
    const y2 = Math.max(0, Math.min(origH, (Math.max(dragStart.cy, dragCurrent.cy) - offY) / scale));

    if (x2 - x1 >= 12 && y2 - y1 >= 12) {
      state.gtDrawnBoxes.push([x1, y1, x2, y2]);
      syncTextareaFromDrawnBoxes();
    }
    dragStart = null;
    dragCurrent = null;
    renderGtDrawCanvas();
  });

  $("#btn-gt-sample").addEventListener("click", () => {
    if (state.lastResponse?.matched_gt_boxes) {
      state.gtDrawnBoxes = state.lastResponse.matched_gt_boxes.map((b) => [...b]);
      syncTextareaFromDrawnBoxes();
      renderGtDrawCanvas();
    }
  });
  $("#btn-gt-undo").addEventListener("click", () => {
    state.gtDrawnBoxes.pop();
    syncTextareaFromDrawnBoxes();
    renderGtDrawCanvas();
  });
  $("#btn-gt-clear").addEventListener("click", () => {
    state.gtDrawnBoxes = [];
    syncTextareaFromDrawnBoxes();
    renderGtDrawCanvas();
  });
  $("#gt-format").addEventListener("change", syncTextareaFromDrawnBoxes);

  async function runEvaluation() {
    if (!state.selectedFile && !state.selectedSampleId) return;
    const fd = buildImageFormData();
    fd.set("modes", "baseline,ssl,supervised");
    fd.append("gt_boxes", $("#gt-textarea").value.trim());
    fd.append("gt_format", $("#gt-format").value);
    fd.append("allow_sample_gt", "0");

    const btn = $("#btn-run-eval");
    btn.disabled = true;
    btn.textContent = "Menghitung...";
    try {
      const res = await fetch("/api/evaluate", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Gagal mengevaluasi.");

      state.gtDrawnBoxes = (data.gt_boxes_xyxy || []).map((b) => [...b]);
      renderGtDrawCanvas();
      renderEvaluationResults(data);
    } catch (err) {
      alert(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Hitung Metrik RSNA Official & IoU";
    }
  }

  $("#btn-run-eval").addEventListener("click", runEvaluation);

  function renderEvaluationResults(data) {
    const ev = data.evaluation || {};
    const gtCount = (data.gt_boxes_xyxy || []).length;
    $("#eval-case-pill").textContent = `Fraksi ${data.fraction}% · ${gtCount} Kotak GT`;

    const cards = $("#eval-cards");
    cards.innerHTML = "";
    const tbody = $("#eval-tbody");
    tbody.innerHTML = "";

    MODE_ORDER.filter((m) => ev[m]).forEach((mode) => {
      const item = ev[mode];
      const scoreDisp = item.official_score === null ? "TN (Dikecualikan)" : item.official_score.toFixed(4);
      const color = MODE_COLORS[mode];

      const maxIouDisp = gtCount > 0 ? item.max_iou.toFixed(2) : "—";
      const box = document.createElement("div");
      box.className = "eval-model-box";
      box.style.borderTop = `3px solid ${color}`;
      box.innerHTML = `
        <div style="font-size:12px;font-weight:700">${MODE_TITLES[mode]}</div>
        <div class="eval-score-big" style="color:#0F172A">${scoreDisp}</div>
        <div class="eval-sub-line">F1@50: <strong>${item.f1_50.toFixed(4)}</strong> · Maks IoU: <strong>${maxIouDisp}</strong> · Prediksi: ${item.num_predictions} kotak · Conf ≥ ${item.conf_threshold.toFixed(2)}</div>
        <span class="eval-status-tag">${item.status_label}</span>
      `;
      cards.appendChild(box);

      const p = item.per_iou || {};
      const fmtIou = (k) => (p[k] === null || p[k] === undefined ? "—" : p[k].toFixed(2));
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${MODE_TITLES[mode]}</strong></td>
        <td class="mono"><strong>${item.official_score === null ? "TN" : item.official_score.toFixed(4)}</strong></td>
        <td class="mono">${maxIouDisp}</td>
        <td class="mono">${fmtIou("0.40")}</td>
        <td class="mono">${fmtIou("0.50")}</td>
        <td class="mono">${fmtIou("0.60")}</td>
        <td class="mono">${fmtIou("0.70")}</td>
        <td class="mono">${fmtIou("0.75")}</td>
        <td class="mono">${item.tp_50} / ${item.fp_50} / ${item.fn_50}</td>
        <td class="mono">${item.precision_50.toFixed(2)} / ${item.recall_50.toFixed(2)} / ${item.f1_50.toFixed(2)}</td>
        <td>${item.status_label}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  /* =========================================================================
   * Tab 3: 12-Experiment Dashboard
   * ====================================================================== */
  async function loadExperiments() {
    try {
      const res = await fetch("/api/experiments");
      const data = await res.json();
      if (!res.ok) return;
      state.experiments = data;
      renderDashboard();
    } catch (_) {}
  }

  $$("#dash-metric-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#dash-metric-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.dashMetric = btn.dataset.metric;
      renderDashboardChart();
    });
  });

  function renderDashboard() {
    const d = state.experiments;
    if (!d) return;
    $("#dash-sha").textContent = `Manifest SHA-256: ${(d.manifest_sha256 || "").slice(0, 16)}...`;

    const findRow = (f, m) => d.rows.find((r) => r.fraction === f && r.mode === m);
    const b100 = findRow(100, "baseline");
    const s100 = findRow(100, "ssl");
    const u100 = findRow(100, "supervised");

    $("#dash-kpis").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Baseline @ 100% (Test)</div>
        <div class="kpi-val">${b100 ? b100.rsna_official_test.toFixed(4) : "-"}</div>
        <div class="kpi-foot">RSNA Official · Neg FP ${b100 ? b100.neg_fp_rate.toFixed(2) : "-"}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Continual SSL @ 100% (Test)</div>
        <div class="kpi-val" style="color:#059669">${s100 ? s100.rsna_official_test.toFixed(4) : "-"}</div>
        <div class="kpi-foot">Neg FP terendah ${s100 ? s100.neg_fp_rate.toFixed(2) : "-"}% · Spesifisitas ${s100 ? s100.specificity.toFixed(2) : "-"}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Supervised @ 100% (Test)</div>
        <div class="kpi-val" style="color:#D97706">${u100 ? u100.rsna_official_test.toFixed(4) : "-"}</div>
        <div class="kpi-foot">Recall@50 tertinggi · mAP50:95 ${u100 ? u100.coco_map_50_95.toFixed(4) : "-"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Protokol Seragam</div>
        <div class="kpi-val">12 Run</div>
        <div class="kpi-foot">4 Fraksi (25–100%) × 3 Mode · N_test = 2.668</div>
      </div>
    `;

    const tbody = $("#dash-tbody");
    tbody.innerHTML = "";
    d.rows.forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono"><strong>${r.fraction}%</strong></td>
        <td><span class="dot" style="background:${MODE_COLORS[r.mode]};margin-right:6px"></span><strong>${r.mode}</strong></td>
        <td class="mono">${r.conf_threshold.toFixed(2)}</td>
        <td class="mono"><strong>${r.rsna_official_test.toFixed(4)}</strong></td>
        <td class="mono">${r.rsna_official_valid.toFixed(4)}</td>
        <td class="mono">${r.rsna_pos_test.toFixed(4)}</td>
        <td class="mono">${r.coco_map_50_95.toFixed(4)}</td>
        <td class="mono">${r.coco_mar_500.toFixed(4)}</td>
        <td class="mono">${r.f1_50.toFixed(4)}</td>
        <td class="mono">${r.neg_fp_rate.toFixed(2)}%</td>
        <td class="mono">${r.specificity.toFixed(2)}%</td>
        <td class="mono">ep ${r.peak_coco_epoch} → ep ${r.peak_rsna_epoch} (+${r.epoch_lag})</td>
      `;
      tbody.appendChild(tr);
    });

    renderDashboardChart();
  }

  function renderDashboardChart() {
    const d = state.experiments;
    if (!d) return;
    const metric = state.dashMetric;
    const fracs = d.fractions || [25, 50, 75, 100];
    const vals = d.rows.map((r) => r[metric]);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const padV = Math.max((maxV - minV) * 0.18, 0.008);
    const yLo = Math.max(0, minV - padV);
    const yHi = maxV + padV;

    const W = 780, H = 290, mL = 62, mR = 28, mT = 24, mB = 46;
    const pW = W - mL - mR;
    const pH = H - mT - mB;
    const xPos = (f) => mL + ((f - 25) / 75) * pW;
    const yPos = (v) => mT + pH - ((v - yLo) / Math.max(yHi - yLo, 1e-6)) * pH;

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:310px;display:block">`;
    // Horizontal gridlines
    for (let i = 0; i <= 4; i++) {
      const v = yLo + (i / 4) * (yHi - yLo);
      const y = yPos(v);
      svg += `<line x1="${mL}" y1="${y}" x2="${W - mR}" y2="${y}" stroke="#E2E8F0" stroke-width="1"/>`;
      const lbl = metric === "neg_fp_rate" ? `${v.toFixed(1)}%` : v.toFixed(3);
      svg += `<text x="${mL - 10}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748B" font-family="Consolas,monospace">${lbl}</text>`;
    }
    // X axis ticks
    fracs.forEach((f) => {
      const x = xPos(f);
      svg += `<line x1="${x}" y1="${mT}" x2="${x}" y2="${mT + pH}" stroke="#F1F5F9" stroke-width="1"/>`;
      svg += `<text x="${x}" y="${H - 18}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">${f}%</text>`;
    });

    // Series lines & markers
    MODE_ORDER.forEach((mode) => {
      const pts = fracs.map((f) => {
        const r = d.rows.find((x) => x.fraction === f && x.mode === mode);
        return { f, v: r ? r[metric] : 0 };
      });
      const col = MODE_COLORS[mode];
      const poly = pts.map((p) => `${xPos(p.f)},${yPos(p.v)}`).join(" ");
      svg += `<polyline fill="none" stroke="${col}" stroke-width="3" points="${poly}"/>`;
      pts.forEach((p) => {
        const cx = xPos(p.f), cy = yPos(p.v);
        svg += `<circle cx="${cx}" cy="${cy}" r="5.5" fill="${col}" stroke="#FFFFFF" stroke-width="2"/>`;
        const t = metric === "neg_fp_rate" ? `${p.v.toFixed(1)}%` : p.v.toFixed(4);
        svg += `<text x="${cx}" y="${cy - 10}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${col}" font-family="Consolas,monospace">${t}</text>`;
      });
    });

    svg += `</svg>`;
    $("#dash-chart").innerHTML = svg;
  }

  initApp();
})();
