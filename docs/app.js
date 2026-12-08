/* ==========================================================================
   ¿Te Mata o Te lo Comes? — Lógica Editorial & Gráficos Nativos Chart.js
   ========================================================================== */

(() => {
  "use strict";

  let reportData = null;
  let browserModel = null;
  let staticMode = Boolean(window.__STATIC_MODE__);
  let activeDictFilter = "all";
  let livePredictTimer = null;
  let featureChartInstance = null;
  let rocPrChartInstance = null;
  let probZonesChartInstance = null;

  const $ = (id) => document.getElementById(id);
  const fmtInt = (n) => new Intl.NumberFormat("es-ES").format(Number(n));

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function refreshIcons() {
    if (window.lucide && typeof window.lucide.createIcons === "function") {
      window.lucide.createIcons();
    }
  }

  // ---------- 1. Navegación, Progreso y Scroll Spy ----------
  function initNavigation() {
    const progressEl = $("readingProgress");
    const navToggle = $("navToggle");
    const mobileMenu = $("mobileMenu");
    const allNavLinks = Array.from(document.querySelectorAll("header .nav-link"));
    const desktopLinks = Array.from(document.querySelectorAll("#navLinksDesktop .nav-link"));
    const sections = desktopLinks
      .map((a) => document.querySelector(a.getAttribute("href")))
      .filter(Boolean);

    navToggle.addEventListener("click", () => {
      const isHidden = mobileMenu.classList.toggle("hidden");
      navToggle.setAttribute("aria-expanded", String(!isHidden));
    });

    allNavLinks.forEach((a) => {
      a.addEventListener("click", () => {
        mobileMenu.classList.add("hidden");
        navToggle.setAttribute("aria-expanded", "false");
      });
    });

    const mobileCta = $("mobileCtaBtn");
    if (mobileCta) {
      mobileCta.addEventListener("click", () => {
        mobileMenu.classList.add("hidden");
        navToggle.setAttribute("aria-expanded", "false");
      });
    }

    function onScroll() {
      const scrollTop = window.scrollY;
      const docHeight = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docHeight > 0 ? Math.min(100, Math.max(0, (scrollTop / docHeight) * 100)) : 0;
      progressEl.style.width = `${pct.toFixed(1)}%`;

      let currentId = sections[0]?.id || "inicio";
      const offset = 160;
      for (const sec of sections) {
        if (sec.offsetTop - offset <= scrollTop) {
          currentId = sec.id;
        }
      }
      allNavLinks.forEach((a) => {
        a.classList.toggle("active", a.getAttribute("href") === `#${currentId}`);
      });
    }

    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  // ---------- 2. Aparición editorial sutil ----------
  function initReveal() {
    const items = Array.from(document.querySelectorAll(".reveal-fade"));
    function checkVisible() {
      const vh = window.innerHeight || 900;
      items.forEach((el) => {
        if (el.classList.contains("visible")) return;
        const rect = el.getBoundingClientRect();
        if (rect.top < vh + 90 && rect.bottom > -90) {
          el.classList.add("visible");
        }
      });
    }

    if ("IntersectionObserver" in window) {
      const io = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              entry.target.classList.add("visible");
              io.unobserve(entry.target);
            }
          });
        },
        { threshold: 0.02, rootMargin: "40px 0px 40px 0px" }
      );
      items.forEach((el) => io.observe(el));
    } else {
      items.forEach((el) => el.classList.add("visible"));
    }

    window.addEventListener("scroll", checkVisible, { passive: true });
    window.addEventListener("hashchange", () => setTimeout(checkVisible, 50));
    checkVisible();
  }

  // ---------- 3. Modal de Parámetros JSON ----------
  function initModal() {
    const backdrop = $("modalBackdrop");
    const titleEl = $("modalTitle");
    const bodyEl = $("modalBody");
    const closeBtn = $("modalClose");

    function close() {
      backdrop.classList.remove("open");
    }

    closeBtn.addEventListener("click", close);
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) close();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") close();
    });

    $("viewParamsBtn").addEventListener("click", () => {
      if (!reportData) return;
      titleEl.textContent = "Hiperparámetros, semilla y versiones reproducibles";
      bodyEl.innerHTML = `<pre class="bg-white border border-hairline rounded-2xl p-5 font-mono text-xs text-forest overflow-x-auto">${escapeHtml(
        JSON.stringify(
          {
            random_state: reportData.modeling.random_state,
            selected_model: reportData.modeling.selected_model,
            selected_hyperparameters: reportData.modeling.selected_hyperparameters,
            baseline_hyperparameters: reportData.modeling.baseline_hyperparameters,
            versions: {
              python: reportData.reproducibility.python_version,
              catboost: reportData.reproducibility.catboost_version,
              scikit_learn: reportData.reproducibility.scikit_learn_version,
              pandas: reportData.reproducibility.pandas_version,
              numpy: reportData.reproducibility.numpy_version,
            },
            generated_at_utc: reportData.generated_at_utc,
          },
          null,
          2
        )
      )}</pre>`;
      backdrop.classList.add("open");
    });
  }

  // ---------- 4. Diccionario Interactivo (Fase 1) ----------
  function renderDictionary() {
    if (!reportData) return;
    const query = ($("dictSearch").value || "").trim().toLowerCase();
    const rows = reportData.dataset.dictionary.filter((item) => {
      if (activeDictFilter !== "all" && item.status !== activeDictFilter) return false;
      if (!query) return true;
      const haystack = `${item.column} ${item.role} ${item.meaning} ${item.reason} ${item.unit}`.toLowerCase();
      return haystack.includes(query);
    });

    const tbody = $("dictTableBody");
    if (rows.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" class="py-8 px-4 text-center text-moss">No se encontraron variables para «${escapeHtml(query)}».</td></tr>`;
      return;
    }

    tbody.innerHTML = rows
      .map((item) => {
        const roleStyle =
          item.status === "target"
            ? "text-crimson font-semibold"
            : item.status === "input"
            ? "text-leaf font-semibold"
            : "text-moss";
        const nullColor = item.null_count === 0 ? "text-leaf" : "text-crimson";
        const nullLabel = item.null_count === 0 ? "0 %" : `${item.null_pct} %`;
        return `
          <tr class="hover:bg-sagePale/60 transition-colors">
            <td class="py-3.5 px-4 font-mono text-sm font-semibold text-forest whitespace-nowrap">${escapeHtml(item.column)}</td>
            <td class="py-3.5 px-4 font-mono text-xs whitespace-nowrap ${roleStyle}">${escapeHtml(item.role)}</td>
            <td class="py-3.5 px-4 text-sm">
              <div class="text-forest font-medium">${escapeHtml(item.type)}</div>
              <div class="font-mono text-xs text-moss">${escapeHtml(item.unit)}</div>
            </td>
            <td class="py-3.5 px-4 font-mono text-sm font-semibold whitespace-nowrap ${nullColor}">${nullLabel}</td>
            <td class="py-3.5 px-4 text-sm leading-relaxed">
              <div class="text-forest font-medium">${escapeHtml(item.meaning)}</div>
              <div class="text-moss mt-0.5 text-[0.86rem]">${escapeHtml(item.reason)}</div>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  // ---------- 5. Visualizaciones Nativas Interactivas (Fase 4) ----------
  function renderInteractiveConfusionMatrix(cm, cbTest) {
    const edibleTotal = cm.tn + cm.fp;
    const poisonTotal = cm.fn + cm.tp;
    const pct = (n, d) => (d > 0 ? ((n / d) * 100).toFixed(2) : "0.00");

    $("cmValTN").textContent = fmtInt(cm.tn);
    $("cmPctTN").textContent = `${pct(cm.tn, edibleTotal)} % de comestibles reales`;

    $("cmValFP").textContent = fmtInt(cm.fp);
    $("cmPctFP").textContent = `${pct(cm.fp, edibleTotal)} % de comestibles reales`;

    $("cmValFN").textContent = fmtInt(cm.fn);
    $("cmPctFN").textContent = `${pct(cm.fn, poisonTotal)} % de venenosos reales`;

    $("cmValTP").textContent = fmtInt(cm.tp);
    $("cmPctTP").textContent = `${pct(cm.tp, poisonTotal)} % de venenosos reales`;

    const details = {
      tn: `<strong class="text-leaf">Verdaderos Negativos (${fmtInt(cm.tn)} · ${pct(cm.tn, edibleTotal)} %):</strong> ejemplares realmente comestibles aprobados correctamente para consumo seguro (Especificidad = ${cbTest.specificity_edible_pct.toFixed(2)} %).`,
      fp: `<strong class="text-terra">Falsos Positivos (${fmtInt(cm.fp)} · ${pct(cm.fp, edibleTotal)} %):</strong> falsa alarma conservadora — ejemplares comestibles descartados o derivados a laboratorio sin riesgo para la salud humana.`,
      fn: `<strong class="text-crimson">Falsos Negativos (${fmtInt(cm.fn)} · ${pct(cm.fn, poisonTotal)} %):</strong> error de mayor riesgo vital. La ponderación <code class="font-mono text-xs">class_weights=[1.0, 1.4]</code> redujo estos casos al mínimo, logrando Recall Venenoso = ${cbTest.recall_poisonous_pct.toFixed(2)} % (meta ≥ 97 %).`,
      tp: `<strong class="text-leaf">Verdaderos Positivos (${fmtInt(cm.tp)} · ${pct(cm.tp, poisonTotal)} %):</strong> hongos venenosos interceptados correctamente antes de ser manipulados o consumidos (Precision = ${cbTest.precision_poisonous_pct.toFixed(2)} %).`,
    };

    const inspector = $("cmInspector");
    const cells = Array.from(document.querySelectorAll(".cm-cell"));

    function selectCell(key) {
      cells.forEach((c) => c.classList.toggle("is-active", c.getAttribute("data-cm-key") === key));
      inspector.innerHTML = details[key] || details.fn;
    }

    cells.forEach((cell) => {
      const key = cell.getAttribute("data-cm-key");
      cell.addEventListener("mouseenter", () => selectCell(key));
      cell.addEventListener("click", () => selectCell(key));
    });

    selectCell("fn");
  }

  function applyChartDefaults() {
    if (!window.Chart) return;
    window.Chart.defaults.font.family = "'Plus Jakarta Sans', system-ui, sans-serif";
    window.Chart.defaults.font.size = 13;
    window.Chart.defaults.color = "#3B5249";
  }

  function renderFeatureImportanceChart(importances) {
    const canvas = $("featureImportanceChart");
    if (!canvas || !window.Chart) return;
    if (featureChartInstance) featureChartInstance.destroy();

    const isCompact = window.innerWidth < 640;
    const wrapLabel = (text, maxLen = 15) => {
      if (!isCompact || text.length <= maxLen) return text;
      const words = text.split(" ");
      const lines = [];
      let current = "";
      words.forEach((w) => {
        if ((current + " " + w).trim().length > maxLen && current) {
          lines.push(current);
          current = w;
        } else {
          current = (current + " " + w).trim();
        }
      });
      if (current) lines.push(current);
      return lines;
    };
    const ordered = [...importances].sort((a, b) => b.importance_pct - a.importance_pct);
    featureChartInstance = new window.Chart(canvas, {
      type: "bar",
      data: {
        labels: ordered.map((d) => wrapLabel(d.label_es)),
        datasets: [
          {
            label: "Contribución relativa (%)",
            data: ordered.map((d) => d.importance_pct),
            backgroundColor: ordered.map((d) => (d.is_derived ? "#C86432" : "#276749")),
            borderRadius: 8,
            borderSkipped: false,
            maxBarThickness: isCompact ? 16 : 22,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "#18302A",
            titleColor: "#FAF8F3",
            bodyColor: "#DCEEE8",
            padding: 12,
            cornerRadius: 10,
            titleFont: { family: "'Plus Jakarta Sans', sans-serif", size: 13, weight: "600" },
            bodyFont: { family: "'JetBrains Mono', monospace", size: 12 },
            callbacks: {
              label: (ctx) => {
                const item = ordered[ctx.dataIndex];
                const kind = item.is_derived ? "Ratio interno derivado" : "Entrada observable en campo";
                return ` ${ctx.parsed.x.toFixed(2)} % · ${kind}`;
              },
            },
          },
        },
        scales: {
          x: {
            beginAtZero: true,
            grid: { color: "#E2EAE4" },
            border: { display: false },
            ticks: {
              font: { family: "'JetBrains Mono', monospace", size: isCompact ? 10 : 12 },
              callback: (val) => `${val}%`,
            },
            title: {
              display: true,
              text: "Importancia relativa en CatBoost (%)",
              color: "#18302A",
              font: { weight: "600", size: isCompact ? 11 : 13 },
            },
          },
          y: {
            grid: { display: false },
            border: { display: false },
            ticks: {
              autoSkip: false,
              color: "#18302A",
              font: { size: isCompact ? 10 : 13, weight: "500" },
            },
          },
        },
      },
    });
  }

  function renderRocPrChart(chartData, mode = "roc") {
    const canvas = $("rocPrChart");
    if (!canvas || !window.Chart || !chartData) return;
    if (rocPrChartInstance) rocPrChartInstance.destroy();

    const isRoc = mode === "roc";
    const series = isRoc ? chartData.roc : chartData.pr;
    const metricLabel = isRoc ? "ROC-AUC" : "PR-AUC";
    const cbScore = isRoc ? series.auc_catboost : series.ap_catboost;
    const rfScore = isRoc ? series.auc_random_forest : series.ap_random_forest;

    $("rocPrCaption").textContent = isRoc
      ? `CatBoost + 3 ratios alcanza ROC-AUC = ${cbScore.toFixed(4)} frente a ${rfScore.toFixed(4)} de Random Forest, maximizando la captura de especies tóxicas con mínima tasa de falsas alarmas.`
      : `En la curva Precision–Recall sobre la clase venenosa, CatBoost alcanza PR-AUC = ${cbScore.toFixed(4)} frente a ${rfScore.toFixed(4)} del baseline, sosteniendo >98 % de precisión incluso al superar el 99 % de Recall.`;

    const datasets = [
      {
        label: `CatBoost + Ratios (${metricLabel} = ${cbScore.toFixed(4)})`,
        data: series.catboost,
        borderColor: "#276749",
        backgroundColor: "rgba(39, 103, 73, 0.10)",
        borderWidth: 3,
        pointRadius: 0,
        pointHoverRadius: 5,
        fill: isRoc,
        tension: 0.15,
      },
      {
        label: `Random Forest Baseline (${metricLabel} = ${rfScore.toFixed(4)})`,
        data: series.random_forest,
        borderColor: "#C86432",
        borderDash: [6, 5],
        borderWidth: 2.2,
        pointRadius: 0,
        pointHoverRadius: 5,
        fill: false,
        tension: 0.15,
      },
    ];

    if (isRoc) {
      datasets.push({
        label: "Azar (AUC = 0.50)",
        data: [
          { x: 0, y: 0 },
          { x: 1, y: 1 },
        ],
        borderColor: "#9AB0A4",
        borderDash: [3, 4],
        borderWidth: 1.5,
        pointRadius: 0,
        pointHoverRadius: 0,
        fill: false,
      });
    }

    const isCompact = window.innerWidth < 640;
    rocPrChartInstance = new window.Chart(canvas, {
      type: "line",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "nearest", intersect: false },
        plugins: {
          legend: {
            position: "bottom",
            labels: {
              usePointStyle: true,
              boxWidth: 10,
              padding: isCompact ? 10 : 18,
              color: "#18302A",
              font: { size: isCompact ? 11 : 13, weight: "500" },
            },
          },
          tooltip: {
            backgroundColor: "#18302A",
            titleColor: "#FAF8F3",
            bodyColor: "#DCEEE8",
            padding: 12,
            cornerRadius: 10,
            bodyFont: { family: "'JetBrains Mono', monospace", size: 12 },
            callbacks: {
              title: (items) => {
                const x = items[0]?.parsed?.x ?? 0;
                return isRoc
                  ? `Tasa de Falsos Positivos (FPR): ${(x * 100).toFixed(2)} %`
                  : `Recall Venenoso: ${(x * 100).toFixed(2)} %`;
              },
              label: (ctx) => {
                const y = ctx.parsed.y;
                const yName = isRoc ? "Recall" : "Precision";
                return ` ${ctx.dataset.label.split("(")[0].trim()}: ${yName} ${(y * 100).toFixed(2)} %`;
              },
            },
          },
        },
        scales: {
          x: {
            type: "linear",
            min: 0,
            max: 1,
            grid: { color: "#E2EAE4" },
            border: { display: false },
            ticks: {
              font: { family: "'JetBrains Mono', monospace", size: 12 },
              callback: (v) => `${Math.round(v * 100)}%`,
            },
            title: {
              display: true,
              text: isRoc ? "Tasa de Falsos Positivos (FPR)" : "Recall (Sensibilidad clase Venenosa)",
              color: "#18302A",
              font: { weight: "600", size: 13 },
            },
          },
          y: {
            min: isRoc ? 0 : 0.5,
            max: 1.01,
            grid: { color: "#E2EAE4" },
            border: { display: false },
            ticks: {
              font: { family: "'JetBrains Mono', monospace", size: 12 },
              callback: (v) => `${Math.round(v * 100)}%`,
            },
            title: {
              display: true,
              text: isRoc ? "Tasa de Verdaderos Positivos (Recall)" : "Precision (Valor Predictivo Positivo)",
              color: "#18302A",
              font: { weight: "600", size: 13 },
            },
          },
        },
      },
    });
  }

  function renderProbZonesChart(hist) {
    const canvas = $("probZonesChart");
    if (!canvas || !window.Chart || !hist) return;
    if (probZonesChartInstance) probZonesChartInstance.destroy();

    const zoneForIndex = (idx) => {
      const start = idx * 5;
      if (start < 30) return "Zona Apta (< 30 %)";
      if (start < 70) return "Zona de Incertidumbre / Laboratorio (30–70 %)";
      return "Zona Peligro Letal (> 70 %)";
    };

    probZonesChartInstance = new window.Chart(canvas, {
      type: "bar",
      data: {
        labels: hist.labels,
        datasets: [
          {
            label: "Comestible real (e)",
            data: hist.edible.map((v) => (v > 0 ? v : null)),
            backgroundColor: "#276749",
            borderRadius: 5,
          },
          {
            label: "Venenoso real (p)",
            data: hist.poisonous.map((v) => (v > 0 ? v : null)),
            backgroundColor: "#B83227",
            borderRadius: 5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "#18302A",
            titleColor: "#FAF8F3",
            bodyColor: "#DCEEE8",
            padding: 12,
            cornerRadius: 10,
            bodyFont: { family: "'JetBrains Mono', monospace", size: 12 },
            callbacks: {
              title: (items) => {
                const idx = items[0]?.dataIndex ?? 0;
                return `Rango ${hist.labels[idx]} · ${zoneForIndex(idx)}`;
              },
              label: (ctx) => ` ${ctx.dataset.label}: ${fmtInt(ctx.parsed.y)} ejemplares`,
            },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            border: { display: false },
            ticks: {
              font: { family: "'JetBrains Mono', monospace", size: 11 },
              maxRotation: 45,
              minRotation: 0,
            },
            title: {
              display: true,
              text: "Probabilidad predicha de toxicidad (%)",
              color: "#18302A",
              font: { weight: "600", size: 13 },
            },
          },
          y: {
            type: "logarithmic",
            min: 0.8,
            grid: { color: "#E2EAE4" },
            border: { display: false },
            ticks: {
              font: { family: "'JetBrains Mono', monospace", size: 11 },
              callback: (v) => {
                if ([1, 10, 100, 1000, 10000].includes(Number(v))) return fmtInt(v);
                return "";
              },
            },
            title: {
              display: true,
              text: "Ejemplares en prueba (escala log)",
              color: "#18302A",
              font: { weight: "600", size: 13 },
            },
          },
        },
      },
    });
  }

  // ---------- 6. Poblar Fases CRISP-ML(Q) desde /api/metadata ----------
  function populateSections(data) {
    const ds = data.dataset;
    const ev = data.evaluation;
    const cbTest = ev.test_metrics_catboost;
    const cm = cbTest.confusion_matrix;

    // Hero KPIs
    $("heroRecall").textContent = `${cbTest.recall_poisonous_pct.toFixed(2)} %`;
    $("heroAcc").textContent = `${cbTest.accuracy_pct.toFixed(2)} %`;
    $("heroRows").textContent = fmtInt(ds.raw_rows);

    // Fase 1
    $("p1RawRows").textContent = fmtInt(ds.raw_rows);
    $("p1RawCols").textContent = fmtInt(ds.raw_columns);
    $("p1Balance").textContent = `${ds.poisonous_pct} % venenosos / ${ds.edible_pct} % comestibles`;
    renderDictionary();

    // Fase 2
    $("f2Raw").textContent = fmtInt(ds.raw_rows);
    $("f2Clean").textContent = fmtInt(ds.clean_rows);
    $("f2DupSub").textContent = `−${fmtInt(ds.duplicates_removed)} duplicados exactos`;
    $("f2Train").textContent = fmtInt(ds.train_rows);
    $("f2Test").textContent = fmtInt(ds.test_rows);

    $("prepStepsList").innerHTML = data.preparation.steps
      .map((step) => {
        const deltaText =
          step.rows_before === step.rows_after
            ? `${fmtInt(step.rows_after)} filas`
            : `de ${fmtInt(step.rows_before)} a ${fmtInt(step.rows_after)} filas`;
        return `
          <li class="py-4 grid grid-cols-1 md:grid-cols-12 gap-2 md:gap-6 items-baseline">
            <span class="md:col-span-1 font-mono text-sm font-semibold text-terra">0${step.order}</span>
            <div class="md:col-span-8">
              <h4 class="text-[0.98rem] font-semibold text-forest">${escapeHtml(step.title)}</h4>
              <p class="text-[0.9rem] text-moss mt-1 leading-relaxed">${escapeHtml(step.justification)}</p>
            </div>
            <span class="md:col-span-3 md:text-right font-mono text-xs text-leaf font-semibold">${deltaText}</span>
          </li>
        `;
      })
      .join("");

    // Fase 3 Hiperparámetros
    const hp = data.modeling.selected_hyperparameters;
    const hpEntries = [
      ["iterations", hp.iterations],
      ["learning_rate", hp.learning_rate],
      ["depth", hp.depth],
      ["class_weights", `[${hp.class_weights.join(", ")}]`],
      ["cat_features", hp.cat_features.join(", ")],
      ["random_state", hp.random_state],
    ];
    $("hpGrid").innerHTML = hpEntries
      .map(
        ([k, v]) => `
          <div class="py-3 flex items-baseline justify-between gap-4">
            <dt class="font-mono text-sm text-moss">${escapeHtml(k)}</dt>
            <dd class="font-mono text-sm font-semibold text-forest text-right">${escapeHtml(v)}</dd>
          </div>`
      )
      .join("");

    // Fase 3 CV tabla
    $("cvTableBody").innerHTML = data.modeling.cv_comparison
      .map((m) => {
        const rowBg = m.selected ? "bg-skyMist/70 font-semibold text-forest" : "text-moss";
        return `
          <tr class="${rowBg}">
            <td class="py-3.5 px-4 text-forest">${escapeHtml(m.name)}</td>
            <td class="py-3.5 px-4 text-sm ${m.selected ? "text-leaf font-semibold" : "text-moss"}">${escapeHtml(m.role)}</td>
            <td class="py-3.5 px-4 font-mono text-sm">${m.accuracy_pct.toFixed(2)} % <span class="text-moss font-normal text-xs">±${m.accuracy_pct_std}</span></td>
            <td class="py-3.5 px-4 font-mono text-sm ${m.selected ? "text-leaf" : ""}">${m.recall_poisonous_pct.toFixed(2)} % <span class="text-moss font-normal text-xs">±${m.recall_poisonous_pct_std}</span></td>
            <td class="py-3.5 px-4 font-mono text-sm">${m.f1_score_pct.toFixed(2)} %</td>
            <td class="py-3.5 px-4 font-mono text-sm">${m.roc_auc.toFixed(4)}</td>
          </tr>`;
      })
      .join("");

    // Fase 4 Métricas Test 20 %
    $("evalTestN").textContent = fmtInt(ds.test_rows);
    $("qa4TestN").textContent = fmtInt(ds.test_rows);

    const metricItems = [
      {
        label: "Recall Venenoso",
        val: `${cbTest.recall_poisonous_pct.toFixed(2)} %`,
        sub: `Meta ≥ 97 % · Solo ${cm.fn} falsos negativos`,
        accent: "border-leaf",
        valColor: "text-leaf",
      },
      {
        label: "Accuracy Global",
        val: `${cbTest.accuracy_pct.toFixed(2)} %`,
        sub: `Meta ≥ 95 % · Baseline RF: ${ev.test_metrics_rf_baseline.accuracy_pct.toFixed(2)} %`,
        accent: "border-leaf",
        valColor: "text-forest",
      },
      {
        label: "F1-Score (Venenoso)",
        val: `${cbTest.f1_score_pct.toFixed(2)} %`,
        sub: `Precision ${cbTest.precision_poisonous_pct.toFixed(2)} % · Especif. ${cbTest.specificity_edible_pct.toFixed(2)} %`,
        accent: "border-hairline",
        valColor: "text-forest",
      },
      {
        label: "ROC-AUC (Test)",
        val: cbTest.roc_auc.toFixed(4),
        sub: `PR-AUC ${cbTest.pr_auc.toFixed(4)} · Brier ${cbTest.brier_score}`,
        accent: "border-hairline",
        valColor: "text-forest",
      },
    ];

    $("evalMetricsGrid").innerHTML = metricItems
      .map(
        (m) => `
          <div class="border-t-2 ${m.accent} pt-4">
            <p class="font-mono text-xs uppercase tracking-wider text-moss">${m.label}</p>
            <p class="font-mono text-3xl font-semibold ${m.valColor} mt-2">${m.val}</p>
            <p class="text-sm text-moss mt-1.5 leading-relaxed">${m.sub}</p>
          </div>`
      )
      .join("");

    // Renderizar las 4 visualizaciones nativas interactivas
    let activeCurveMode = "roc";
    let lastCompactState = window.innerWidth < 640;
    applyChartDefaults();
    renderInteractiveConfusionMatrix(cm, cbTest);
    renderFeatureImportanceChart(ev.feature_importances);
    if (ev.chart_data) {
      renderRocPrChart(ev.chart_data, activeCurveMode);
      renderProbZonesChart(ev.chart_data.probability_histogram);

      document.querySelectorAll(".curve-tab").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.querySelectorAll(".curve-tab").forEach((b) => {
            b.classList.remove("bg-leaf", "text-bone");
            b.classList.add("text-moss");
          });
          btn.classList.remove("text-moss");
          btn.classList.add("bg-leaf", "text-bone");
          activeCurveMode = btn.getAttribute("data-curve") || "roc";
          renderRocPrChart(ev.chart_data, activeCurveMode);
        });
      });
    }

    let chartResizeTimer = null;
    window.addEventListener("resize", () => {
      const nowCompact = window.innerWidth < 640;
      if (nowCompact === lastCompactState) return;
      clearTimeout(chartResizeTimer);
      chartResizeTimer = setTimeout(() => {
        lastCompactState = window.innerWidth < 640;
        renderFeatureImportanceChart(ev.feature_importances);
        if (ev.chart_data) {
          renderRocPrChart(ev.chart_data, activeCurveMode);
          renderProbZonesChart(ev.chart_data.probability_histogram);
        }
      }, 180);
    });

    $("zonesCaption").textContent =
      `Separación bimodal nítida sobre los ${fmtInt(ds.test_rows)} especímenes de prueba: solo el ${cbTest.uncertainty_zone_pct} % cae en la Zona de Incertidumbre (30 % – 70 %), manteniéndose muy por debajo del umbral de alerta mensual del 12 %.`;

    $("evalConclusionText").innerHTML =
      `El modelo <strong class="text-forest">CatBoost Classifier (+ 3 ratios morfológicos internos)</strong> supera ambos criterios de éxito definidos en la Fase 1: alcanza <strong class="font-mono text-forest">${cbTest.accuracy_pct.toFixed(2)} % de Accuracy</strong> (+${(cbTest.accuracy_pct - 95).toFixed(2)} pts sobre 95 %) y <strong class="font-mono text-leaf">${cbTest.recall_poisonous_pct.toFixed(2)} % de Recall Venenoso</strong> (+${(cbTest.recall_poisonous_pct - 97).toFixed(2)} pts sobre 97 %). ` +
      `<em>Alcance:</em> herramienta académica de apoyo basada en 173 especies catalogadas que complementa —nunca sustituye— la verificación presencial de un micólogo.`;

    // Fase 5 Reproducibilidad
    $("reproTableBody").innerHTML = data.reproducibility.files
      .map(
        (f) => `
          <tr class="hover:bg-sagePale/60">
            <td class="py-3 px-4 font-mono text-sm font-semibold text-forest whitespace-nowrap">${escapeHtml(f.name)}</td>
            <td class="py-3 px-4 text-sm text-moss">${escapeHtml(f.role)}</td>
          </tr>`
      )
      .join("");

    // Fase 6 Monitoreo
    $("monBaselineHint").textContent =
      `Línea base actual en prueba: ${cbTest.uncertainty_zone_pct} %. Si las consultas mensuales en 30 % – 70 % superan el 12 %, se activa auditoría de deriva y reentrenamiento.`;
  }

  // ---------- 7. Laboratorio Experimental (Fase 5) ----------
  function styleSegmentedButtons(containerId, activeValue) {
    $(containerId)
      .querySelectorAll(".seg-btn")
      .forEach((btn) => {
        const isActive = btn.getAttribute("data-value") === activeValue;
        btn.classList.toggle("bg-leaf", isActive);
        btn.classList.toggle("text-bone", isActive);
        btn.classList.toggle("border-leaf", isActive);
        btn.classList.toggle("bg-white", !isActive);
        btn.classList.toggle("text-moss", !isActive);
        btn.classList.toggle("border-hairline", !isActive);
      });
  }

  function populateFormControls(data) {
    const opts = data.form_options;

    const shapeSel = $("capShape");
    shapeSel.innerHTML = Object.entries(opts.cap_shapes)
      .map(([code, label]) => `<option value="${code}">${escapeHtml(label)} (${code})</option>`)
      .join("");

    const capColSel = $("capColor");
    capColSel.innerHTML = Object.entries(opts.cap_colors)
      .map(([code, meta]) => `<option value="${code}">${escapeHtml(meta.label)} (${code})</option>`)
      .join("");

    const gillColSel = $("gillColor");
    gillColSel.innerHTML = Object.entries(opts.gill_colors)
      .map(([code, meta]) => `<option value="${code}">${escapeHtml(meta.label)} (${code})</option>`)
      .join("");

    function updateSwatches() {
      const capMeta = opts.cap_colors[capColSel.value];
      const gillMeta = opts.gill_colors[gillColSel.value];
      if (capMeta) $("capColorSwatch").style.backgroundColor = capMeta.hex;
      if (gillMeta) $("gillColorSwatch").style.backgroundColor = gillMeta.hex;
    }

    capColSel.addEventListener("change", () => {
      updateSwatches();
      clearPresetHighlight();
      scheduleLivePredict();
    });
    gillColSel.addEventListener("change", () => {
      updateSwatches();
      clearPresetHighlight();
      scheduleLivePredict();
    });
    shapeSel.addEventListener("change", () => {
      clearPresetHighlight();
      scheduleLivePredict();
    });

    const pairs = [
      ["capDiameterRange", "capDiameter"],
      ["stemHeightRange", "stemHeight"],
      ["stemWidthRange", "stemWidth"],
    ];
    pairs.forEach(([rangeId, numId]) => {
      const r = $(rangeId);
      const n = $(numId);
      r.addEventListener("input", () => {
        n.value = r.value;
        clearPresetHighlight();
        scheduleLivePredict();
      });
      n.addEventListener("input", () => {
        const val = parseFloat(n.value);
        if (!Number.isNaN(val)) {
          r.value = Math.min(parseFloat(r.max), Math.max(parseFloat(r.min), val));
          clearPresetHighlight();
          scheduleLivePredict();
        }
      });
    });

    function bindSegmented(containerId, hiddenId) {
      const wrap = $(containerId);
      const hidden = $(hiddenId);
      wrap.querySelectorAll(".seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const val = btn.getAttribute("data-value");
          hidden.value = val;
          styleSegmentedButtons(containerId, val);
          clearPresetHighlight();
          scheduleLivePredict();
        });
      });
    }
    bindSegmented("bruiseToggle", "bruiseInput");
    bindSegmented("seasonToggle", "seasonInput");

    const presets = data.deployment.preset_cases;
    $("presetsGrid").innerHTML = presets
      .map((c) => {
        const z = c.training_result.zone;
        const pct = c.training_result.probability_poisonous_pct.toFixed(2);
        const dotColor = z === "danger" ? "bg-crimson" : z === "safe" ? "bg-leaf" : "bg-terra";
        const labelColor = z === "danger" ? "text-crimson" : z === "safe" ? "text-leaf" : "text-terra";
        return `
          <button type="button" data-preset-id="${c.id}" data-zone="${z}" class="preset-tab soft-surface text-left bg-bone p-5 border border-hairline hover:border-forest transition-colors flex flex-col gap-1.5">
            <div class="flex items-center justify-between gap-2 w-full">
              <span class="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-wider font-semibold ${labelColor}">
                <span class="w-2.5 h-2.5 rounded-full ${dotColor}"></span>
                ${escapeHtml(c.badge)}
              </span>
              <span class="font-mono text-xs text-moss font-semibold">${pct} %</span>
            </div>
            <span class="font-editorial text-lg font-semibold text-forest">${escapeHtml(c.title)}</span>
            <span class="text-sm text-moss leading-relaxed">${escapeHtml(c.subtitle)}</span>
          </button>`;
      })
      .join("");

    document.querySelectorAll(".preset-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = presets.find((p) => p.id === btn.getAttribute("data-preset-id"));
        if (preset) applyPresetCase(preset, updateSwatches);
      });
    });

    $("predictForm").addEventListener("submit", (e) => {
      e.preventDefault();
      runPrediction();
    });

    if (presets.length > 0) {
      applyPresetCase(presets[0], updateSwatches);
    }
  }

  function clearPresetHighlight() {
    document.querySelectorAll(".preset-tab").forEach((b) => {
      b.classList.remove("border-crimson", "border-terra", "border-leaf", "bg-white", "ring-1", "ring-crimson/25", "ring-terra/25", "ring-leaf/25");
      b.classList.add("border-hairline", "bg-bone");
    });
  }

  function highlightPresetTab(presetId, zone) {
    clearPresetHighlight();
    const btn = document.querySelector(`.preset-tab[data-preset-id="${presetId}"]`);
    if (!btn) return;
    btn.classList.remove("border-hairline", "bg-bone");
    btn.classList.add("bg-white", "ring-1");
    if (zone === "danger") btn.classList.add("border-crimson", "ring-crimson/25");
    else if (zone === "safe") btn.classList.add("border-leaf", "ring-leaf/25");
    else btn.classList.add("border-terra", "ring-terra/25");
  }

  function applyPresetCase(preset, updateSwatchesFn) {
    const inp = preset.inputs;
    $("capDiameter").value = inp["cap-diameter"];
    $("capDiameterRange").value = inp["cap-diameter"];
    $("capShape").value = inp["cap-shape"];
    $("capColor").value = inp["cap-color"];
    $("bruiseInput").value = inp["does-bruise-or-bleed"];
    styleSegmentedButtons("bruiseToggle", inp["does-bruise-or-bleed"]);
    $("gillColor").value = inp["gill-color"];
    $("stemHeight").value = inp["stem-height"];
    $("stemHeightRange").value = inp["stem-height"];
    $("stemWidth").value = inp["stem-width"];
    $("stemWidthRange").value = inp["stem-width"];
    $("seasonInput").value = inp["season"];
    styleSegmentedButtons("seasonToggle", inp["season"]);

    if (typeof updateSwatchesFn === "function") updateSwatchesFn();

    highlightPresetTab(preset.id, preset.training_result.zone);
    runPrediction(preset);
  }

  function readFormPayload() {
    return {
      "cap-diameter": parseFloat($("capDiameter").value),
      "cap-shape": $("capShape").value,
      "cap-color": $("capColor").value,
      "does-bruise-or-bleed": $("bruiseInput").value,
      "gill-color": $("gillColor").value,
      "stem-height": parseFloat($("stemHeight").value),
      "stem-width": parseFloat($("stemWidth").value),
      "season": $("seasonInput").value,
    };
  }

  function scheduleLivePredict() {
    if (!$("livePredictToggle").checked) return;
    clearTimeout(livePredictTimer);
    livePredictTimer = setTimeout(() => runPrediction(), 150);
  }

  async function runPrediction(explicitPreset = null) {
    const payload = readFormPayload();
    if (
      Number.isNaN(payload["cap-diameter"]) ||
      Number.isNaN(payload["stem-height"]) ||
      Number.isNaN(payload["stem-width"])
    ) {
      return;
    }

    const submitBtn = $("predictSubmitBtn");
    submitBtn.disabled = true;

    try {
      let res;
      if (staticMode && browserModel) {
        res = browserModel.evaluateFull(payload, reportData?.deployment?.preset_cases || []);
      } else {
        const resp = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!resp.ok) {
          const err = await resp.json().catch(() => ({}));
          throw new Error(err.detail || "Error al ejecutar inferencia.");
        }
        res = await resp.json();
      }
      renderPredictionResult(res, explicitPreset);
    } catch (err) {
      $("actionTitle").textContent = "Error de inferencia";
      $("actionDetail").textContent = err.message;
    } finally {
      submitBtn.disabled = false;
    }
  }

  function renderPredictionResult(res, explicitPreset = null) {
    const pct = Math.min(100, Math.max(0, Number(res.probability_poisonous_pct)));
    const angle = -90 + (pct / 100) * 180;
    $("gaugeNeedle").style.transform = `rotate(${angle.toFixed(2)}deg)`;

    const pctEl = $("resultPct");
    const zoneLabelEl = $("actionZoneLabel");
    const actionBlock = $("actionBlock");
    const panel = $("resultPanel");

    pctEl.textContent = `${pct.toFixed(2)} %`;
    $("resultClass").textContent = res.predicted_class;

    const colorMap = {
      danger: { text: "text-crimson", border: "border-crimson" },
      warning: { text: "text-terra", border: "border-terra" },
      safe: { text: "text-leaf", border: "border-leaf" },
    };
    const cm = colorMap[res.zone] || colorMap.warning;

    pctEl.className = `font-mono text-4xl font-semibold -mt-1 ${cm.text}`;
    zoneLabelEl.className = `font-mono text-xs uppercase tracking-[0.12em] font-semibold mb-1 ${cm.text}`;
    actionBlock.className = `border-l-2 pl-4 mb-6 ${cm.border}`;
    panel.className = `bg-bone soft-surface p-5 sm:p-8 flex flex-col justify-between h-full border ${cm.border}`;

    zoneLabelEl.textContent = res.zone_label;
    $("actionTitle").textContent = res.action_title;
    $("actionDetail").textContent = res.action_detail;
    $("actionChecklist").innerHTML = (res.protocol_steps || [])
      .map((step) => `<li class="flex items-start gap-2"><span class="text-moss">·</span><span>${escapeHtml(step)}</span></li>`)
      .join("");

    const d = res.derived_features || {};
    $("derivedRatioH").textContent = d.height_to_cap_ratio !== undefined ? `${d.height_to_cap_ratio.toFixed(2)}×` : "--";
    $("derivedSlender").textContent = d.stem_slenderness !== undefined ? `${d.stem_slenderness.toFixed(2)}` : "--";
    $("derivedHasStem").textContent = d.has_stem === 1 ? "Sí" : "Sésil";

    let matchedPreset = explicitPreset;
    if (!matchedPreset && res.matched_preset_id && reportData) {
      matchedPreset = reportData.deployment.preset_cases.find((p) => p.id === res.matched_preset_id) || null;
    }

    const expBox = $("caseExplanationBox");
    const calNote = $("caseCalibrationNote");
    const valGrid = $("validationPresetGrid");
    const valCustom = $("validationCustomNote");

    if (matchedPreset) {
      $("caseExplanationTitle").textContent = matchedPreset.title;
      $("caseExplanationText").textContent = matchedPreset.explanation;
      if (matchedPreset.calibration_note) {
        calNote.textContent = matchedPreset.calibration_note;
        calNote.classList.remove("hidden");
      } else {
        calNote.classList.add("hidden");
      }
      expBox.classList.remove("hidden");

      const expectedPct = Number(matchedPreset.training_result.probability_poisonous_pct);
      const errorMargin = Math.abs(pct - expectedPct);
      $("valExpected").textContent = `${expectedPct.toFixed(2)} %`;
      $("valObtained").textContent = `${pct.toFixed(2)} %`;
      $("valErrorMargin").textContent = `${errorMargin.toFixed(2)} %`;
      valGrid.classList.remove("hidden");
      valCustom.classList.add("hidden");
    } else {
      expBox.classList.add("hidden");
      expBox.removeAttribute("open");
      valGrid.classList.add("hidden");
      valCustom.classList.remove("hidden");
    }
  }

  // ---------- 8. Verificación QA en vivo (nota editorial Q5) ----------
  async function loadQaVerify() {
    try {
      let qa;
      if (staticMode && browserModel && reportData) {
        const presets = reportData.deployment.preset_cases || [];
        let maxAbsDiff = 0;
        const zones = new Set();
        for (const p of presets) {
          const live = browserModel.evaluateFull(p.inputs, presets);
          const diff = Math.abs(live.probability_poisonous - Number(p.training_result.probability_poisonous));
          if (diff > maxAbsDiff) maxAbsDiff = diff;
          zones.add(live.zone);
        }
        qa = {
          verified: maxAbsDiff < 1e-4 && zones.size === 3,
          max_abs_diff: maxAbsDiff,
          distinct_zones_count: zones.size,
        };
      } else {
        const resp = await fetch("/api/qa-verify");
        if (!resp.ok) throw new Error("No se pudo verificar QA Fase 5.");
        qa = await resp.json();
      }

      $("qaPhase5Summary").innerHTML = qa.verified
        ? `Verificación aprobada: los 3 casos precargados coinciden exactamente entre su valor esperado y el valor obtenido en esta web (margen de error = <code class="font-mono text-xs">${(qa.max_abs_diff * 100).toFixed(4)} %</code>, <strong>${qa.distinct_zones_count}/3 protocolos distintos</strong>). Puedes comprobarlo caso por caso en el bloque «Validación del resultado».`
        : `Se detectó una diferencia durante la verificación (${(qa.max_abs_diff * 100).toFixed(4)} %).`;
    } catch (err) {
      $("qaPhase5Summary").textContent = `Error al verificar coincidencia en vivo: ${err.message}`;
    }
  }

  // ---------- Bootstrap ----------
  async function bootstrap() {
    refreshIcons();
    initNavigation();
    initReveal();
    initModal();

    $("dictSearch").addEventListener("input", renderDictionary);
    $("dictFilterTabs")
      .querySelectorAll(".dict-tab")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          $("dictFilterTabs")
            .querySelectorAll(".dict-tab")
            .forEach((b) => {
              b.classList.remove("font-semibold", "text-forest", "border-forest");
              b.classList.add("text-moss", "border-transparent");
            });
          btn.classList.remove("text-moss", "border-transparent");
          btn.classList.add("font-semibold", "text-forest", "border-forest");
          activeDictFilter = btn.getAttribute("data-filter");
          renderDictionary();
        });
      });

    try {
      if (!staticMode) {
        try {
          const resp = await fetch("/api/metadata");
          if (resp.ok && (resp.headers.get("content-type") || "").includes("application/json")) {
            reportData = await resp.json();
          } else {
            staticMode = true;
          }
        } catch (_) {
          staticMode = true;
        }
      }

      if (staticMode) {
        const [repResp, cbResp] = await Promise.all([
          fetch("./static-data/report.json"),
          fetch("./static-data/catboost_model.json"),
        ]);
        if (!repResp.ok) throw new Error("No se pudo cargar ./static-data/report.json.");
        if (!cbResp.ok) throw new Error("No se pudo cargar ./static-data/catboost_model.json.");
        const [repJson, cbJson] = await Promise.all([repResp.json(), cbResp.json()]);
        reportData = repJson;
        if (typeof window.CatBoostBrowserModel !== "function") {
          throw new Error("Motor CatBoostBrowserModel no disponible.");
        }
        browserModel = new window.CatBoostBrowserModel(cbJson);
      }

      populateSections(reportData);
      populateFormControls(reportData);
      loadQaVerify();
      refreshIcons();
    } catch (err) {
      console.error(err);
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
