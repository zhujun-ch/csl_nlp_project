const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

const MAX_ABSTRACT = 1600;
const SEARCH_PAGE = 6;
const LIBRARY_PAGE = 12;
const HISTORY_KEY = "csl-analysis-history-v2";
const LEGACY_HISTORY_KEY = "analysis-history";
const SPLIT_LABELS = { test: "测试集", dev: "验证集", train: "训练集" };
const DEFAULT_QUICK_QUERIES = [
  "核桃壳 活性炭",
  "酵母菌 发酵",
  "浮选 脱硫",
  "园林绿化 养护",
  "中药 临床应用",
];

const els = {
  input: $("#abstract"),
  lengthCount: $("#length-count"),
  tokenHint: $("#token-hint"),
  sourceBanner: $("#source-banner"),
  sampleChips: $("#sample-chips"),
  topKGroup: $("#top-k-group"),
  runAll: $("#run-all"),
  clearBtn: $("#clear"),
  randomBtn: $("#random-paper"),
  pickerWrap: $("#inline-picker"),
  pickerInput: $("#paper-picker-input"),
  pickerClear: $("#paper-picker-clear"),
  pickerDropdown: $("#paper-picker-dropdown"),
  resultsStack: $("#results-stack"),
  staleBanner: $("#stale-banner"),
  rerunStale: $("#rerun-stale"),
  copyReport: $("#copy-report"),
  summaryBadge: $("#analysis-summary-badge"),
  query: $("#query"),
  queryClear: $("#query-clear"),
  filter: $("#discipline-filter"),
  searchForm: $("#search-form"),
  searchBtn: $("#search-button"),
  searchFromKw: $("#search-from-keywords"),
  quickLabel: $("#quick-search-label"),
  quickChips: $("#quick-search-chips"),
  searchSummary: $("#search-summary"),
  searchResults: $("#search-results"),
  loadMore: $("#load-more"),
  historyList: $("#history-list"),
  clearHistory: $("#clear-history"),
  historyCountBadge: $("#history-count-badge"),
  navHistoryCount: $("#nav-history-count"),
  libraryModal: $("#library-modal"),
  libraryQuery: $("#library-query"),
  libraryQueryClear: $("#library-query-clear"),
  librarySplitTabs: $("#library-split-tabs"),
  libraryDiscipline: $("#library-discipline"),
  libraryOnlyCls: $("#library-only-cls"),
  libraryStatus: $("#library-status"),
  libraryList: $("#library-list"),
  libraryLoadMore: $("#library-load-more"),
  serviceState: $("#service-state"),
  toast: $("#toast"),
};

const state = {
  topK: 5,
  activeView: "all",
  loadedPaper: null,
  fulltextTerms: null,
  fulltextInput: null,
  analyzedText: "",
  moduleText: { keywords: "", classify: "", title: "" },
  results: { keywords: null, classify: null, title: null },
  latencies: { keywords: null, classify: null, title: null },
  controllers: {
    keywords: null,
    classify: null,
    title: null,
    search: null,
    picker: null,
    library: null,
  },
  samples: [],
  stats: null,
  search: { query: "", discipline: "", offset: 0, total: 0, loaded: 0, hasMore: false },
  library: { q: "", split: "all", discipline: "", onlyClassified: false, offset: 0, total: 0, loaded: 0, hasMore: false },
};

const EMPTY_MESSAGES = {
  title: "点击“一键分析”或“生成标题”，模型将根据摘要内容生成学术论文标题草稿。",
  classify: "运行学科识别后，可查看门类与细分学科，以及两个模型的前三候选。",
  keywords: "提取后展示候选词及排序分数，点击词条即可检索相关论文。",
};

const ANALYSIS_TOOLS = {
  keywords: { title: "关键词提取", description: "输入或载入一篇摘要，选择关键词数量并查看词项权重。" },
  classify: { title: "学科识别", description: "输入或载入一篇摘要，比较综合预测与两个模型的学科判断。" },
  title: { title: "标题生成", description: "输入或载入一篇摘要，生成标题草稿并对照原文。" },
};

/* ---------- Utilities ---------- */
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function debounce(fn, delay) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
}

function toast(message) {
  els.toast.textContent = message;
  els.toast.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { els.toast.hidden = true; }, 2200);
}

async function copyText(text, label) {
  try {
    await navigator.clipboard.writeText(text);
    toast("已复制" + (label || ""));
  } catch {
    toast("复制失败，请手动选择文字");
  }
}

function formatNumber(n) {
  return typeof n === "number" ? n.toLocaleString("zh-CN") : "--";
}

function highlight(parent, text, terms) {
  const usable = [...new Set((terms || []).filter((t) => t && t.length > 0))]
    .sort((a, b) => b.length - a.length);
  if (!usable.length) {
    parent.append(text || "");
    return parent;
  }
  const escaped = usable.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const pattern = new RegExp("(" + escaped.join("|") + ")", "gi");
  String(text || "").split(pattern).forEach((part, index) => {
    if (index % 2 === 1) parent.append(el("mark", "", part));
    else if (part) parent.append(part);
  });
  return parent;
}

function splitTag(split) {
  const span = el("span", `tag tag-split ${split || ""}`, SPLIT_LABELS[split] || split || "语料");
  return span;
}

function abortTask(key) {
  if (state.controllers[key]) {
    state.controllers[key].abort();
    state.controllers[key] = null;
  }
}

async function apiPost(path, payload, signal) {
  const started = performance.now();
  const response = await fetch("/api/" + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  let data = {};
  try { data = await response.json(); } catch { /* non-JSON */ }
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "请求失败，请检查输入内容。");
  }
  return { data, elapsedMs: Math.round(performance.now() - started) };
}

async function apiGet(path, params = {}, signal) {
  const url = new URL("/api/" + path, location.origin);
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, String(v));
  }
  const started = performance.now();
  const response = await fetch(url, { signal });
  let data = {};
  try { data = await response.json(); } catch { /* non-JSON */ }
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "加载数据失败。");
  }
  return { data, elapsedMs: Math.round(performance.now() - started) };
}

/* ---------- View & Module Helpers ---------- */
function setView(view) {
  state.activeView = view;
  els.resultsStack.dataset.activeView = view;
  for (const tab of $$(".view-tab")) {
    tab.setAttribute("aria-selected", String(tab.dataset.view === view));
  }
}

function currentResult(name) {
  return state.moduleText[name] === els.input.value.trim() ? state.results[name] : null;
}

function setModuleState(name, status) {
  const mod = $("#module-" + name);
  mod.classList.remove("is-loading", "has-result", "has-error");
  if (status) mod.classList.add(status);
  const tab = $(`.view-tab[data-view="${name}"]`);
  if (tab) {
    const existing = tab.querySelector(".tab-dot");
    if (status === "has-result" && !existing) tab.append(el("span", "tab-dot"));
    if (status !== "has-result" && existing) existing.remove();
  }
}

function renderSkeleton(panel, message) {
  const wrap = el("div", "skeleton-wrap");
  wrap.append(
    el("div", "skeleton-line lg"),
    el("div", "skeleton-line"),
    el("div", "skeleton-line sm"),
  );
  const caption = el("div", "loading-caption");
  caption.append(el("span", "spinner"), el("span", "", message));
  wrap.append(caption);
  panel.replaceChildren(wrap);
}

function resetModule(name) {
  state.results[name] = null;
  state.latencies[name] = null;
  state.moduleText[name] = "";
  setModuleState(name, "");
  $("#latency-" + name).textContent = "";
  $("#result-" + name).replaceChildren(el("div", "empty-state", EMPTY_MESSAGES[name]));
}

function resetAllResults() {
  for (const name of ["title", "classify", "keywords"]) {
    abortTask(name);
    resetModule(name);
  }
  state.analyzedText = "";
  els.staleBanner.hidden = true;
  updateAnalysisHeader();
  renderQuickSearchChips();
}

function updateAnalysisHeader() {
  const tool = currentAnalysisTool();
  const doneCount = Object.keys(ANALYSIS_TOOLS).filter(currentResult).length;
  els.copyReport.hidden = tool ? !currentResult(tool) : doneCount === 0;
  els.copyReport.querySelector("span").textContent = tool ? "复制结果" : "复制报告";
  els.copyReport.title = tool ? "复制本工具结果" : "复制当前摘要的 Markdown 报告";
  els.summaryBadge.hidden = Boolean(tool) || doneCount === 0;
  els.summaryBadge.textContent = `已完成 ${doneCount} / 3 项`;
}

/* ---------- Editor & Loaded Reference Paper ---------- */
function updateCounters() {
  $("#module-keywords .module-model").textContent = state.fulltextTerms ? "全文加权" : "短语排序";
  $('label[for="abstract"]').textContent = state.fulltextTerms ? "全文生成的摘要（编辑后将改用摘要提词）" : "论文摘要正文";
  const len = els.input.value.length;
  els.lengthCount.textContent = `${len} / ${MAX_ABSTRACT}`;
  els.lengthCount.classList.toggle("limit", len > MAX_ABSTRACT * 0.92);
  if (len > 500) {
    els.tokenHint.textContent = "拟题输入上限为 512 词元";
  } else {
    els.tokenHint.textContent = "";
  }
}

function updateStaleBanner() {
  const current = els.input.value.trim();
  const tool = currentAnalysisTool();
  const hasStale = (tool ? [tool] : Object.keys(ANALYSIS_TOOLS)).some(
    (k) => state.results[k] && state.moduleText[k] && state.moduleText[k] !== current,
  );
  els.staleBanner.hidden = !(hasStale && current);
}

function renderSourceBanner() {
  const paper = state.loadedPaper;
  if (!paper) {
    els.sourceBanner.hidden = true;
    els.sourceBanner.replaceChildren();
    updateActiveSampleChip();
    return;
  }
  els.sourceBanner.hidden = false;
  const top = el("div", "source-banner-top");
  const left = el("div", "picker-tags");
  left.append(
    el("span", "tag", paper.discipline || "未分类"),
    splitTag(paper.split),
    el("span", "tag-code", paper.source_key),
  );
  if (paper.in_classifier === false) {
    left.append(el("span", "tag tag-warn", "训练范围外"));
  }
  const unlink = el("button", "btn btn-ghost btn-xs", "解除关联");
  unlink.type = "button";
  unlink.addEventListener("click", () => {
    state.loadedPaper = null;
    renderSourceBanner();
    rerenderCompletedResults();
  });
  top.append(left, unlink);

  const titleLine = el("div", "source-banner-title", "原文标题：" + paper.title);
  const parts = [top, titleLine];

  if (paper.keywords && paper.keywords.length) {
    const kwRow = el("div", "source-banner-kw");
    kwRow.append(el("span", "", "参考关键词："));
    for (const kw of paper.keywords) {
      const btn = el("button", "paper-kw-chip", kw);
      btn.type = "button";
      btn.title = `在检索库中检索「${kw}」`;
      btn.addEventListener("click", () => jumpToSearch(kw));
      kwRow.append(btn);
    }
    parts.push(kwRow);
  }
  els.sourceBanner.replaceChildren(...parts);
  updateActiveSampleChip();
}

function updateActiveSampleChip() {
  const activeKey = state.loadedPaper?.source_key || "";
  for (const chip of $$("#sample-chips .chip")) {
    chip.classList.toggle("active", chip.dataset.key === activeKey);
  }
}

function loadPaper(paper, autoAnalyze = false) {
  state.fulltextTerms = null;
  state.fulltextInput = null;
  state.loadedPaper = {
    source_key: paper.source_key,
    split: paper.split || "test",
    title: paper.title || "",
    abstract: paper.abstract || "",
    discipline: paper.discipline || "",
    keywords: Array.isArray(paper.keywords) ? paper.keywords : [],
    in_classifier: paper.in_classifier,
  };
  els.input.value = paper.abstract || "";
  updateCounters();
  renderSourceBanner();
  resetAllResults();
  closePickerDropdown();
  if (autoAnalyze) {
    runCurrentAnalysis();
  }
}

/* ---------- Result Renderers ---------- */
function renderTitle(panel, result) {
  const titleText = result.title || "";
  const hero = el("div", "title-hero", titleText || "模型未生成有效标题。");
  const actions = el("div", "result-actions-row");

  if (titleText) {
    const copyBtn = el("button", "btn btn-subtle btn-xs", "复制标题");
    copyBtn.type = "button";
    copyBtn.addEventListener("click", () => copyText(titleText, "生成标题"));

    const searchBtn = el("button", "btn btn-outline btn-xs", "用标题中的词检索");
    searchBtn.type = "button";
    searchBtn.addEventListener("click", () => jumpToSearch(titleText));
    const writeBtn = el("button", "btn btn-outline btn-xs", "带入写作页");
    writeBtn.type = "button";
    writeBtn.addEventListener("click", () => {
      if (currentResult("title") !== result) {
        toast("摘要已修改，请重新生成标题后再带入写作页。");
        return;
      }
      $("#writing").dispatchEvent(new CustomEvent("writing-draft", {
        detail: { text: state.moduleText.title, reference: state.loadedPaper?.title || "", title: titleText },
      }));
      navigateTo("writing");
    });
    actions.append(copyBtn, searchBtn, writeBtn);
  }

  const children = [hero, actions];

  if (result.truncated) {
    children.push(
      el("div", "note-banner", `输入超过 ${result.input_limit || 192} 词元（含提示词），本次仅用摘要前段拟题。请核对后文中的研究结果。`),
    );
  }
  if (state.loadedPaper?.title) {
    const cmp = el("div", "compare-box");
    cmp.append(
      el("span", "compare-label", `对照原文标题（${state.loadedPaper.source_key}）`),
      el("span", "", state.loadedPaper.title),
    );
    children.push(cmp);
  }
  panel.replaceChildren(...children);
}

function buildScoreList(scores, altBar, showAll) {
  const visible = showAll ? scores : scores.slice(0, 3);
  const list = el("ul", showAll && visible.length > 5 ? "score-list expanded" : "score-list");
  visible.forEach(({ label, category, score }, idx) => {
    const li = el("li", idx === 0 ? "score-item top" : "score-item");
    li.append(el("span", "", category ? `${category} / ${label}` : label), el("span", "score-pct", (score * 100).toFixed(1) + "%"));
    const track = el("span", "bar-track");
    const fill = el("span", altBar ? "bar-fill alt" : "bar-fill");
    fill.style.width = `${score * 100}%`;
    track.append(fill);
    li.append(track);
    list.append(li);
  });
  return list;
}

function renderClassify(panel, result) {
  const refDisc = state.loadedPaper?.discipline || "";
  const disciplines = result.disciplines || [];
  const refInScope = disciplines.includes(refDisc);

  const grid = el("div", "model-grid");
  let expanded = false;

  const buildCards = () => {
    grid.replaceChildren();
    for (const [key, label, altBar] of [
      ["svm", "TF-IDF + 线性 SVM", false],
      ["textcnn", "TextCNN 卷积网络", true],
    ]) {
      const card = el("div", "model-card");
      const head = el("div", "model-card-head");
      head.append(el("span", "model-name", label));
      if (result.test_macro_f1 && result.test_macro_f1[key] !== undefined) {
        head.append(el("span", "f1-chip", `Macro-F1 ${result.test_macro_f1[key].toFixed(3)}`));
      }
      const pred = el("div", "model-pred");
      pred.append(el("span", "", result[key]));
      if (refDisc && refInScope) {
        const hit = result[key] === refDisc;
        pred.append(el("span", hit ? "tag tag-ok" : "tag tag-warn", hit ? "命中" : "偏差"));
      }
      card.append(head, pred);
      if (result[key + "_scores"]) {
        card.append(buildScoreList(result[key + "_scores"], altBar, expanded));
      }
      grid.append(card);
    }
  };
  buildCards();

  const verdict = el("div", result.agree ? "verdict-bar agree" : "verdict-bar differ");
  const verdictText = result.agree
    ? `双模型判断一致：${result.svm}`
    : "双模型首选学科不同";
  verdict.append(el("span", "", verdictText));

  const expandLabel = `展开全部 ${disciplines.length} 学科`;
  const toggleScores = el("button", "btn btn-ghost btn-xs", expandLabel);
  toggleScores.type = "button";
  toggleScores.hidden = disciplines.length <= 3;
  toggleScores.setAttribute("aria-expanded", "false");
  toggleScores.addEventListener("click", () => {
    expanded = !expanded;
    toggleScores.textContent = expanded ? "收起至前 3 学科" : expandLabel;
    toggleScores.setAttribute("aria-expanded", String(expanded));
    buildCards();
  });
  verdict.append(toggleScores);

  const children = [];
  if (result.prediction?.candidates?.length) {
    const { candidates, needs_review: needsReview } = result.prediction;
    const summary = el("div", "model-card classification-summary");
    const head = el("div", "model-card-head");
    head.append(el("span", "model-name", result.source === "fulltext" ? "正文分类 · 前三候选" : "摘要分类 · 前三候选"));
    if (needsReview) head.append(el("span", "tag tag-warn", "分数较低，待核对"));
    if (result.test_metrics) {
      const { accuracy, top3_accuracy: top3 } = result.test_metrics;
      head.append(el("span", "f1-chip", `测试集 Top-1 ${(accuracy * 100).toFixed(1)}% · Top-3 ${(top3 * 100).toFixed(1)}%`));
    }
    summary.append(head, buildScoreList(candidates, false, true));
    children.push(summary);
  }
  children.push(grid, verdict);
  if (refDisc) {
    if (refInScope) {
      const cmp = el("div", "compare-box");
      cmp.append(
        el("span", "compare-label", "参考学科"),
        el("span", "", refDisc),
      );
      children.push(cmp);
    } else {
      children.push(
        el(
          "div",
          "note-banner",
          `参考学科为「${refDisc}」。这次预测覆盖 ${disciplines.length} 个学科，以上是该范围内的候选。`,
        ),
      );
    }
  }
  panel.replaceChildren(...children);
}

function renderKeywords(panel, result) {
  $("#module-keywords .module-model").textContent = state.fulltextTerms ? "全文加权"
    : result.method === "phrase" ? "梯度提升 · 短语排序" : "TF-IDF";
  if (!result.items || !result.items.length) {
    panel.replaceChildren(el("div", "empty-state", "未提取到有效关键词，请补充更具体的研究内容。"));
    return;
  }
  const refKws = (state.loadedPaper?.keywords || []).map((k) => k.normalize("NFKC").trim().toLowerCase());
  const toolbar = el("div", "kw-toolbar");
  toolbar.append(el("span", "kw-hint", "点击候选词可检索相关论文"));

  const btns = el("div", "result-actions-row");
  const searchAll = el("button", "btn btn-subtle btn-xs", "用全部关键词检索");
  searchAll.type = "button";
  searchAll.addEventListener("click", () => jumpToSearch(result.items.map((i) => i.term).join(" ")));

  const copyBtn = el("button", "btn btn-ghost btn-xs", "复制关键词");
  copyBtn.type = "button";
  copyBtn.addEventListener("click", () => copyText(result.items.map((i) => i.term).join("、"), "关键词"));
  btns.append(searchAll, copyBtn);
  toolbar.append(btns);

  const list = el("ul", "keyword-list");
  const maxWeight = result.items[0].weight || 1;
  for (const item of result.items) {
    const row = el("li", "keyword-row");
    const btn = el("button", "kw-btn");
    btn.type = "button";
    btn.title = `检索「${item.term}」相关论文`;
    btn.append(el("span", "", item.term));

    const termLower = item.term.toLowerCase();
    if (refKws.includes(termLower)) {
      btn.append(el("span", "kw-match-dot", "参考原词"));
    } else if (refKws.some((rk) => rk && (rk.includes(termLower) || termLower.includes(rk)))) {
      btn.append(el("span", "kw-match-dot", "部分匹配"));
    }
    btn.addEventListener("click", () => jumpToSearch(item.term));

    const track = el("span", "kw-bar-track");
    track.setAttribute("aria-hidden", "true");
    const fill = el("span", "bar-fill");
    fill.style.width = `${Math.max(4, (100 * item.weight) / maxWeight)}%`;
    track.append(fill);

    row.append(btn, track, el("span", "kw-weight", item.weight.toFixed(4)));
    list.append(row);
  }
  panel.replaceChildren(toolbar, list);
}

const renderers = { title: renderTitle, classify: renderClassify, keywords: renderKeywords };

function rerenderCompletedResults() {
  for (const name of ["title", "classify", "keywords"]) {
    if (state.results[name]) {
      renderers[name]($("#result-" + name), state.results[name]);
    }
  }
}

/* ---------- Analysis Execution ---------- */
async function runOne(name, { focusTab = false, saveAfter = false } = {}) {
  const text = els.input.value.trim();
  if (!text) {
    toast("请先输入摘要或从论文库选择一篇论文");
    els.input.focus();
    return null;
  }
  if (focusTab && state.activeView !== "all") {
    setView(name);
  }
  // Clear any sibling modules holding results from a different abstract so outputs never mix
  for (const other of ["title", "classify", "keywords"]) {
    if (other !== name && state.moduleText[other] && state.moduleText[other] !== text) {
      abortTask(other);
      resetModule(other);
    }
  }
  abortTask(name);
  const controller = new AbortController();
  state.controllers[name] = controller;

  const panel = $("#result-" + name);
  const latencyEl = $("#latency-" + name);
  setModuleState(name, "is-loading");
  latencyEl.textContent = "处理中…";
  const loadingMsg = name === "title"
    ? "正在运行 T5-small 束搜索生成标题（首次加载模型约需数秒）…"
    : name === "classify"
      ? "正在并行运行 SVM 与 TextCNN 学科预测…"
      : "正在提取候选短语并计算排序分数…";
  renderSkeleton(panel, loadingMsg);

  const classifyBody = name === "classify" && state.fulltextInput;
  const payload = { text: classifyBody || els.input.value };
  if (name === "keywords") payload.top_k = state.topK;

  try {
    const useFulltext = name === "keywords" && state.fulltextTerms;
    const { data, elapsedMs } = useFulltext
      ? { data: { items: state.fulltextTerms.slice(0, state.topK) }, elapsedMs: null }
      : await apiPost(classifyBody ? "classify?fulltext=true" : name, payload, controller.signal);
    if (state.controllers[name] !== controller) return null;
    state.controllers[name] = null;
    state.results[name] = data;
    state.latencies[name] = elapsedMs;
    state.moduleText[name] = text;
    state.analyzedText = text;
    updateStaleBanner();

    setModuleState(name, "has-result");
    latencyEl.textContent = useFulltext ? "已从正文提取" : `${elapsedMs} ms`;
    renderers[name](panel, data);
    updateAnalysisHeader();
    if (name === "keywords") renderQuickSearchChips();
    if (saveAfter) saveHistory();
    return data;
  } catch (error) {
    if (error.name === "AbortError") return null;
    if (state.controllers[name] !== controller) return null;
    state.controllers[name] = null;
    setModuleState(name, "has-error");
    latencyEl.textContent = "失败";
    panel.replaceChildren(el("div", "error-box", error.message));
    return null;
  }
}

async function runAll() {
  const text = els.input.value.trim();
  if (!text) {
    toast("请先输入摘要或从上方搜索论文载入");
    els.input.focus();
    return;
  }
  els.runAll.disabled = true;
  els.staleBanner.hidden = true;
  state.analyzedText = text;

  try {
    await Promise.allSettled([
      runOne("keywords"),
      runOne("classify"),
      runOne("title"),
    ]);
    if (els.input.value.trim() === text && Object.values(state.results).some(Boolean)) {
      saveHistory();
    }
  } finally {
    els.runAll.disabled = false;
  }
}

function runCurrentAnalysis() {
  const tool = currentAnalysisTool();
  return tool ? runOne(tool, { saveAfter: true }) : runAll();
}

function buildMarkdownReport() {
  const tool = currentAnalysisTool();
  const title = !tool || tool === "title" ? currentResult("title") : null;
  const classification = !tool || tool === "classify" ? currentResult("classify") : null;
  const keywords = !tool || tool === "keywords" ? currentResult("keywords") : null;
  const lines = [tool ? `# ${ANALYSIS_TOOLS[tool].title}结果` : "# 中文论文摘要分析报告", ""];
  if (state.loadedPaper) {
    lines.push(`- **来源论文**：${state.loadedPaper.source_key}（${SPLIT_LABELS[state.loadedPaper.split] || state.loadedPaper.split}）`);
    lines.push(`- **原文标题**：${state.loadedPaper.title}`);
    lines.push(`- **原文学科**：${state.loadedPaper.discipline}`);
    lines.push("");
  }
  if (title?.title) {
    lines.push("## 标题生成 (T5-small)");
    lines.push(`- **生成标题**：${title.title}`);
    if (title.truncated) lines.push(`- *注：摘要超出 ${title.input_limit || 192} 词元上限，仅使用前段生成。*`);
    lines.push("");
  }
  if (classification) {
    const c = classification;
    lines.push(c.source === "fulltext" ? "## 学科识别（正文）" : "## 学科识别（摘要）");
    if (c.prediction?.candidates?.length) {
      const top = c.prediction.candidates[0];
      lines.push(`- **综合预测**：${top.category} / ${top.label}${c.prediction.needs_review ? "（待核对）" : ""}`);
    }
    lines.push(`- **TF-IDF + Linear SVM**：${c.svm}（模型分数 ${(c.svm_scores[0].score * 100).toFixed(1)}%）`);
    lines.push(`- **TextCNN**：${c.textcnn}（模型分数 ${(c.textcnn_scores[0].score * 100).toFixed(1)}%）`);
    lines.push(`- **一致性**：${c.agree ? "两模型一致" : "两模型存在分歧"}`);
    lines.push("");
  }
  if (keywords?.items?.length) {
    lines.push(state.fulltextTerms ? "## 全文关键词（综合加权）"
      : keywords.method === "phrase" ? "## 关键词提取（短语排序）" : "## 关键词提取 (TF-IDF)");
    lines.push(keywords.items.map((i) => `- ${i.term}（${i.weight.toFixed(4)}）`).join("\n"));
    lines.push("");
  }
  lines.push(state.fulltextTerms ? "## 全文自动摘要（抽取式）" : "## 原始摘要");
  lines.push(els.input.value.trim());
  return lines.join("\n");
}

/* ---------- Inline Paper Picker (Abstract Input Search) ---------- */
function closePickerDropdown() {
  els.pickerDropdown.hidden = true;
  els.pickerInput.setAttribute("aria-expanded", "false");
}

function renderPickerDropdown(data, queryText) {
  els.pickerDropdown.replaceChildren();
  els.pickerDropdown.hidden = false;
  els.pickerInput.setAttribute("aria-expanded", "true");

  if (!data.items || !data.items.length) {
    els.pickerDropdown.append(
      el("div", "picker-empty", `未找到与“${queryText}”匹配的论文，请尝试其他关键词或打开论文库浏览。`),
    );
    return;
  }

  for (const item of data.items) {
    const row = el("div", "picker-item");
    row.setAttribute("role", "option");

    const head = el("div", "picker-item-head");
    const titleEl = el("div", "picker-item-title");
    highlight(titleEl, item.title, item.matched_terms.length ? item.matched_terms : [queryText]);
    head.append(titleEl);

    const excerptEl = el("div", "picker-item-excerpt");
    highlight(excerptEl, item.excerpt || item.abstract, item.matched_terms);

    const foot = el("div", "picker-item-foot");
    const tags = el("div", "picker-tags");
    tags.append(
      el("span", "tag", item.discipline),
      splitTag(item.split),
      el("span", "tag-code", item.source_key),
    );

    const actions = el("div", "picker-actions");
    const loadOnly = el("button", "btn btn-outline btn-xs", "载入摘要");
    loadOnly.type = "button";
    loadOnly.addEventListener("click", () => {
      loadPaper(item, false);
      toast(`已载入论文 ${item.source_key}`);
    });

    const loadAndRun = el("button", "btn btn-primary btn-xs", "载入并分析");
    loadAndRun.type = "button";
    loadAndRun.addEventListener("click", () => {
      loadPaper(item, true);
      toast(`已载入 ${item.source_key} 并开始分析`);
    });

    actions.append(loadOnly, loadAndRun);
    foot.append(tags, actions);
    row.append(head, excerptEl, foot);
    els.pickerDropdown.append(row);
  }

  const footer = el("div", "picker-footer");
  footer.append(el("span", "", `共匹配 ${formatNumber(data.total)} 篇论文`));
  const openAll = el("button", "btn btn-ghost btn-xs", "在论文库中查看全部 →");
  openAll.type = "button";
  openAll.addEventListener("click", () => {
    closePickerDropdown();
    openLibraryModal(queryText);
  });
  footer.append(openAll);
  els.pickerDropdown.append(footer);
}

const runInlinePicker = debounce(async () => {
  const q = els.pickerInput.value.trim();
  els.pickerClear.hidden = !q;
  if (!q) {
    abortTask("picker");
    closePickerDropdown();
    return;
  }
  abortTask("picker");
  const controller = new AbortController();
  state.controllers.picker = controller;

  els.pickerDropdown.hidden = false;
  els.pickerDropdown.replaceChildren(el("div", "picker-empty", "正在查询 CSL 论文库…"));

  try {
    const { data } = await apiGet("papers/browse", { q, split: "all", limit: 6 }, controller.signal);
    if (state.controllers.picker !== controller) return;
    renderPickerDropdown(data, q);
  } catch (error) {
    if (error.name === "AbortError") return;
    els.pickerDropdown.replaceChildren(el("div", "picker-empty", error.message));
  }
}, 200);

async function loadRandomPaper() {
  els.randomBtn.disabled = true;
  try {
    const { data } = await apiGet("papers/random", {
      split: "test",
      only_classified: "true",
      exclude: state.loadedPaper?.source_key || "",
    });
    loadPaper(data, true);
    toast(`已随机载入测试集论文 ${data.source_key}（${data.discipline}）`);
  } catch (error) {
    toast(error.message);
  } finally {
    els.randomBtn.disabled = false;
  }
}

/* ---------- Related Paper Retrieval ---------- */
function renderQuickSearchChips() {
  const extracted = currentResult("keywords")?.items?.map((i) => i.term) || [];
  els.searchFromKw.hidden = extracted.length === 0;

  if (extracted.length) {
    els.quickLabel.textContent = "摘要关键词";
    els.quickChips.replaceChildren(
      ...extracted.map((term) => {
        const chip = el("button", "chip", term);
        chip.type = "button";
        chip.addEventListener("click", () => runSearchWith(term));
        return chip;
      }),
    );
  } else {
    els.quickLabel.textContent = "快捷检索";
    els.quickChips.replaceChildren(
      ...DEFAULT_QUICK_QUERIES.map((q) => {
        const chip = el("button", "chip", q);
        chip.type = "button";
        chip.addEventListener("click", () => runSearchWith(q));
        return chip;
      }),
    );
  }
}

function jumpToSearch(term) {
  navigateTo("retrieval");
  runSearchWith(term);
}

function runSearchWith(term) {
  const safe = String(term || "").trim().slice(0, 120);
  els.query.value = safe;
  els.queryClear.hidden = !safe;
  runSearch(true);
}

function renderPaperCard(item, { showSplit = false, onSelect } = {}) {
  const card = el("article", "paper-card");
  const terms = item.matched_terms || [];

  const top = el("div", "paper-card-top");
  const titleEl = el("h3");
  highlight(titleEl, item.title, terms);
  top.append(titleEl);

  const absEl = el("p", "paper-abstract");
  let expanded = false;
  const fullText = item.abstract || item.excerpt || "";
  const shortText = item.excerpt || fullText;
  const canExpand = fullText !== shortText;

  const paintAbstract = () => {
    absEl.replaceChildren();
    highlight(absEl, expanded ? fullText : shortText, terms);
  };
  paintAbstract();

  const foot = el("div", "paper-card-foot");
  const meta = el("div", "paper-meta");
  meta.append(el("span", "tag", item.discipline || "未分类"));
  if (showSplit && item.split) meta.append(splitTag(item.split));
  meta.append(el("span", "tag-code", item.source_key));

  if (terms.length) {
    meta.append(el("span", "", "命中：" + terms.join("、")));
  } else if (item.keywords && item.keywords.length) {
    for (const kw of item.keywords.slice(0, 4)) {
      const kwBtn = el("button", "paper-kw-chip", kw);
      kwBtn.type = "button";
      kwBtn.addEventListener("click", () => {
        if (els.libraryModal.open) els.libraryModal.close();
        jumpToSearch(kw);
      });
      meta.append(kwBtn);
    }
  }

  const actions = el("div", "paper-actions");
  if (canExpand) {
    const expandBtn = el("button", "btn btn-ghost btn-xs", "展开摘要");
    expandBtn.type = "button";
    expandBtn.addEventListener("click", () => {
      expanded = !expanded;
      expandBtn.textContent = expanded ? "收起摘要" : "展开摘要";
      paintAbstract();
    });
    actions.append(expandBtn);
  }

  const loadBtn = el("button", "btn btn-outline btn-xs", "载入摘要");
  loadBtn.type = "button";
  loadBtn.addEventListener("click", () => {
    if (onSelect) onSelect(item, false);
    else {
      loadPaper(item, false);
      navigateTo("analysis");
      toast(`已载入 ${item.source_key} 到摘要输入`);
    }
  });

  const analyzeBtn = el("button", "btn btn-subtle btn-xs", "载入并分析");
  analyzeBtn.type = "button";
  analyzeBtn.addEventListener("click", () => {
    if (onSelect) onSelect(item, true);
    else {
      loadPaper(item, true);
      navigateTo("analysis");
      toast(`已载入 ${item.source_key} 并开始分析`);
    }
  });

  actions.append(loadBtn, analyzeBtn);
  foot.append(meta, actions);
  card.append(top, absEl, foot);
  return card;
}

function updateSearchSummary(elapsedMs) {
  const { total, loaded, discipline } = state.search;
  els.searchSummary.hidden = false;
  els.searchSummary.replaceChildren();

  const left = el("span", "");
  left.textContent = `共找到 ${formatNumber(total)} 篇相关论文 · 当前显示 ${loaded} 篇`
    + (discipline ? `（学科：${discipline}）` : "")
    + (elapsedMs !== undefined ? ` · 耗时 ${elapsedMs} ms` : "");
  els.searchSummary.append(left);

  if (discipline) {
    const clearFilter = el("button", "btn btn-ghost btn-xs", "清除学科筛选 ×");
    clearFilter.type = "button";
    clearFilter.addEventListener("click", () => {
      els.filter.value = "";
      runSearch(true);
    });
    els.searchSummary.append(clearFilter);
  }
}

async function runSearch(fresh) {
  const q = fresh ? els.query.value.trim() : state.search.query;
  if (!q) {
    toast("请输入检索关键词");
    els.query.focus();
    return;
  }
  abortTask("search");
  const controller = new AbortController();
  state.controllers.search = controller;

  if (fresh) {
    state.search = {
      query: q,
      discipline: els.filter.value,
      offset: 0,
      total: 0,
      loaded: 0,
      hasMore: false,
    };
    els.searchSummary.hidden = true;
    els.searchResults.replaceChildren(el("div", "empty-state centered", "正在检索 CSL 文献库…"));
  }
  els.searchBtn.disabled = true;
  els.loadMore.disabled = true;

  try {
    const { data, elapsedMs } = await apiPost(
      "search",
      {
        query: state.search.query,
        discipline: state.search.discipline || null,
        offset: state.search.offset,
        limit: SEARCH_PAGE,
      },
      controller.signal,
    );
    if (state.controllers.search !== controller) return;

    if (fresh) els.searchResults.replaceChildren();

    if (fresh && !data.items.length) {
      els.searchSummary.hidden = true;
      els.searchResults.replaceChildren(
        el("div", "empty-state centered", "没有找到匹配的论文，请尝试减少关键词、换用同义词或切换学科筛选。"),
      );
      els.loadMore.hidden = true;
      return;
    }

    els.searchResults.append(...data.items.map((item) => renderPaperCard(item)));
    state.search.offset += data.items.length;
    state.search.loaded += data.items.length;
    state.search.total = data.total ?? state.search.loaded;
    state.search.hasMore = Boolean(data.has_more);

    updateSearchSummary(fresh ? elapsedMs : undefined);
    const remaining = Math.max(0, state.search.total - state.search.loaded);
    els.loadMore.hidden = !state.search.hasMore;
    if (state.search.hasMore) {
      els.loadMore.textContent = remaining > 0 ? `加载更多（剩余 ${formatNumber(remaining)} 篇）` : "加载更多";
    }
  } catch (error) {
    if (error.name === "AbortError" || state.controllers.search !== controller) return;
    els.searchSummary.hidden = true;
    els.searchResults.replaceChildren(el("div", "error-box", error.message));
    els.loadMore.hidden = true;
  } finally {
    if (state.controllers.search === controller) {
      state.controllers.search = null;
      els.searchBtn.disabled = false;
      els.loadMore.disabled = false;
    }
  }
}

/* ---------- Paper Library Modal ---------- */
function openLibraryModal(initialQuery = "") {
  if (typeof initialQuery === "string" && initialQuery) {
    els.libraryQuery.value = initialQuery;
    els.libraryQueryClear.hidden = false;
  }
  if (!els.libraryModal.open) els.libraryModal.showModal();
  runLibraryBrowse(true);
}

async function runLibraryBrowse(fresh) {
  abortTask("library");
  const controller = new AbortController();
  state.controllers.library = controller;

  if (fresh) {
    state.library.q = els.libraryQuery.value.trim();
    state.library.discipline = els.libraryDiscipline.value;
    state.library.onlyClassified = els.libraryOnlyCls.checked;
    state.library.offset = 0;
    state.library.loaded = 0;
    els.libraryStatus.textContent = "正在检索论文库…";
    els.libraryList.replaceChildren(el("div", "empty-state centered", "正在加载论文列表…"));
    els.libraryLoadMore.hidden = true;
  } else {
    els.libraryLoadMore.disabled = true;
  }

  try {
    const { data } = await apiGet(
      "papers/browse",
      {
        q: state.library.q,
        split: state.library.split,
        discipline: state.library.discipline,
        only_classified: state.library.onlyClassified ? "true" : "false",
        limit: LIBRARY_PAGE,
        offset: state.library.offset,
      },
      controller.signal,
    );
    if (state.controllers.library !== controller) return;
    state.controllers.library = null;

    if (fresh) els.libraryList.replaceChildren();
    if (fresh && !data.items.length) {
      els.libraryStatus.textContent = "共找到 0 篇论文";
      els.libraryList.replaceChildren(
        el("div", "empty-state centered", "当前筛选条件下没有找到匹配论文，请放宽搜索词或切换数据集划分。"),
      );
      els.libraryLoadMore.hidden = true;
      return;
    }

    const onSelect = (paper, autoAnalyze) => {
      els.libraryModal.close();
      loadPaper(paper, autoAnalyze);
      navigateTo(currentAnalysisTool() || "analysis");
      toast(autoAnalyze ? `已载入 ${paper.source_key} 并开始分析` : `已载入论文 ${paper.source_key}`);
    };

    els.libraryList.append(
      ...data.items.map((item) => renderPaperCard(item, { showSplit: true, onSelect })),
    );
    state.library.offset += data.items.length;
    state.library.loaded += data.items.length;
    state.library.total = data.total;
    state.library.hasMore = Boolean(data.has_more);

    els.libraryStatus.textContent = `共 ${formatNumber(data.total)} 篇论文 · 已显示 ${state.library.loaded} 篇`;
    const remaining = Math.max(0, data.total - state.library.loaded);
    els.libraryLoadMore.hidden = !data.has_more;
    els.libraryLoadMore.textContent = remaining > 0 ? `加载更多（剩余 ${formatNumber(remaining)} 篇）` : "加载更多";
  } catch (error) {
    if (error.name === "AbortError") return;
    els.libraryStatus.textContent = "加载失败";
    els.libraryList.replaceChildren(el("div", "error-box", error.message));
  } finally {
    els.libraryLoadMore.disabled = false;
  }
}

const debouncedLibraryBrowse = debounce(() => runLibraryBrowse(true), 220);

/* ---------- History (Full Snapshot Persistence) ---------- */
function readHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (raw) return JSON.parse(raw) || [];
    const legacy = localStorage.getItem(LEGACY_HISTORY_KEY);
    if (legacy) {
      return (JSON.parse(legacy) || []).map((item) => ({
        id: String(item.time || Date.now()),
        text: item.text || "",
        time: item.time || Date.now(),
        title: item.title || "",
        discipline: item.discipline || "",
        topK: 5,
        loadedPaper: null,
        results: null,
      }));
    }
    return [];
  } catch {
    return [];
  }
}

function writeHistory(entries) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(entries.slice(0, 12)));
  } catch {
    // Ignore storage quota issues
  }
}

function saveHistory() {
  const text = els.input.value.trim();
  if (!text) return;
  const matchedResults = {
    keywords: currentResult("keywords"),
    classify: currentResult("classify"),
    title: currentResult("title"),
  };
  const entries = readHistory().filter((e) => e.text !== text);
  entries.unshift({
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    text,
    time: Date.now(),
    title: matchedResults.title?.title || state.loadedPaper?.title || "",
    discipline: matchedResults.classify?.prediction?.candidates[0]?.label || matchedResults.classify?.svm || state.loadedPaper?.discipline || "",
    topK: state.topK,
    loadedPaper: state.loadedPaper ? { ...state.loadedPaper } : null,
    fulltextTerms: state.fulltextTerms,
    results: matchedResults,
    latencies: {
      keywords: matchedResults.keywords ? state.latencies.keywords : null,
      classify: matchedResults.classify ? state.latencies.classify : null,
      title: matchedResults.title ? state.latencies.title : null,
    },
  });
  writeHistory(entries);
  renderHistory();
}

function restoreHistoryEntry(entry) {
  els.input.value = entry.text || "";
  state.loadedPaper = entry.loadedPaper || null;
  state.fulltextTerms = entry.fulltextTerms || null;
  state.fulltextInput = null;
  if (entry.topK) selectTopK(entry.topK, false);
  updateCounters();
  renderSourceBanner();
  resetAllResults();

  if (entry.results && Object.values(entry.results).some(Boolean)) {
    const trimmed = (entry.text || "").trim();
    state.analyzedText = trimmed;
    for (const name of ["title", "classify", "keywords"]) {
      if (entry.results[name]) {
        state.results[name] = entry.results[name];
        state.moduleText[name] = trimmed;
        state.latencies[name] = entry.latencies?.[name] ?? null;
        setModuleState(name, "has-result");
        $("#latency-" + name).textContent = state.latencies[name] ? `${state.latencies[name]} ms` : "缓存";
        renderers[name]($("#result-" + name), entry.results[name]);
      }
    }
    updateAnalysisHeader();
    renderQuickSearchChips();
    toast("已恢复历史摘要与分析结果");
  } else {
    toast("已载入历史摘要");
  }
  navigateTo("analysis");
}

function renderHistory() {
  const entries = readHistory();
  els.clearHistory.hidden = !entries.length;
  els.navHistoryCount.hidden = !entries.length;
  els.navHistoryCount.textContent = String(entries.length);
  els.historyCountBadge.textContent = entries.length ? `已保存 ${entries.length} 条` : "本地保存";

  if (!entries.length) {
    els.historyList.replaceChildren(
      el("li", "empty-state centered history-empty", "完成分析后会自动记录到本地浏览器，方便随时恢复对比。"),
    );
    return;
  }

  els.historyList.replaceChildren(
    ...entries.map((entry) => {
      const li = el("li", "history-item");
      const top = el("div", "history-top");
      const tags = el("div", "picker-tags");
      if (entry.discipline) tags.append(el("span", "tag", entry.discipline));
      if (entry.loadedPaper?.source_key) tags.append(el("span", "tag-code", entry.loadedPaper.source_key));
      const del = el("button", "btn btn-ghost btn-xs", "删除");
      del.type = "button";
      del.addEventListener("click", () => {
        writeHistory(readHistory().filter((e) => e.id !== entry.id));
        renderHistory();
      });
      top.append(tags, del);

      const title = el("div", "history-title", entry.title || entry.text.slice(0, 32));
      const snippet = el("div", "history-snippet", entry.text);

      const foot = el("div", "history-foot");
      const timeStr = new Date(entry.time).toLocaleString("zh-CN", {
        month: "numeric",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
      foot.append(el("span", "history-time", timeStr));

      const restore = el("button", "btn btn-subtle btn-xs", entry.results ? "恢复结果" : "载入摘要");
      restore.type = "button";
      restore.addEventListener("click", () => restoreHistoryEntry(entry));
      foot.append(restore);

      li.append(top, title, snippet, foot);
      return li;
    }),
  );
}

/* ---------- Discipline Select Population ---------- */
function populateDisciplineSelect(selectEl, stats, countField, onlyClassified = false) {
  const current = selectEl.value;
  selectEl.replaceChildren(el("option", "", "全部学科"));
  selectEl.firstElementChild.value = "";

  const visible = onlyClassified
    ? stats.disciplines.filter((d) => d.in_classifier)
    : stats.disciplines;

  const groups = new Map();
  for (const discipline of visible) {
    const group = discipline.category || (discipline.in_classifier ? "分类器覆盖学科" : "其他学科");
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(discipline);
  }

  const appendGroup = (label, items) => {
    if (!items.length) return;
    const group = document.createElement("optgroup");
    group.label = label;
    for (const d of items) {
      const n = d[countField] ?? d.count;
      const opt = el("option", "", `${d.name} (${n})`);
      opt.value = d.name;
      group.append(opt);
    }
    selectEl.append(group);
  };

  for (const [group, items] of groups) appendGroup(group, items);
  const validValues = new Set(visible.map((d) => d.name));
  selectEl.value = validValues.has(current) ? current : "";
}

function selectTopK(value, autoRerun = true) {
  state.topK = Number(value);
  for (const btn of $$("#top-k-group button")) {
    btn.setAttribute("aria-pressed", String(Number(btn.dataset.topk) === state.topK));
  }
  if (autoRerun && state.results.keywords && els.input.value.trim()) {
    runOne("keywords");
  }
}

/* ---------- Page Navigation ---------- */
function currentAnalysisTool() {
  const section = location.hash.slice(1);
  return Object.hasOwn(ANALYSIS_TOOLS, section) ? section : null;
}

function renderPage() {
  const section = location.hash.slice(1);
  const tool = currentAnalysisTool();
  const analysis = Boolean(tool) || section === "analysis";
  const retrieval = section === "retrieval";
  const fulltext = section === "fulltext";
  const history = section === "history";
  const format = section === "format";
  const writing = format || section === "writing";
  const home = !(analysis || retrieval || history || writing || fulltext);
  const active = tool ? "analysis" : format ? "writing" : home ? "home" : section;
  const links = $$(".nav-link");
  $("#workbench").hidden = history || writing;
  $("#home").hidden = !home;
  $("#fulltext").hidden = !fulltext;
  $("#retrieval").hidden = !retrieval;
  $("#analysis").hidden = !analysis;
  $("#analysis-tools").hidden = !analysis;
  $("#history-page").hidden = !history;
  $("#writing").hidden = !writing;
  $("#writing").dataset.formatOnly = String(format);
  $("#writing-draft-panel").hidden = format;
  $("#writing-heading").textContent = format ? "Word 格式检查" : "论文写作辅助";
  $("#writing-description").textContent = format
    ? "上传 Word 初稿，按通用规则检查段落格式并下载修订副本。"
    : "从摘要拟题、核对摘要结构，再检查 Word 初稿的版式。";

  for (const link of links) {
    const selected = link.dataset.nav === active;
    link.classList.toggle("active", selected);
    if (selected) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }

  $("#workspace-heading").textContent = tool ? ANALYSIS_TOOLS[tool].title
    : fulltext ? "全文摘要生成" : analysis ? "摘要综合分析" : retrieval ? "论文检索" : "中文论文工具箱";
  $("#workspace-description").textContent = tool ? ANALYSIS_TOOLS[tool].description
    : fulltext ? "导入一篇中文论文，生成可核对的摘要和全文关键词。"
    : analysis ? "同一篇摘要可以一次完成关键词提取、学科识别和标题生成。"
      : retrieval ? "在 CSL 训练集文献中检索，支持按学科筛选和载入摘要。"
        : "从论文正文生成摘要、提取关键词，再查找相关研究。";
  if (home) $("#start-analysis").textContent = els.input.value.trim() ? "继续分析当前摘要 ↗" : "已有摘要 ↗";
  $("#stats-bar").hidden = analysis || fulltext;
  $("#analysis-result-tabs").hidden = Boolean(tool);
  $("#analysis-actions").dataset.focused = Boolean(tool);
  $("#token-hint").hidden = Boolean(tool && tool !== "title");
  els.topKGroup.closest(".topk-group").hidden = Boolean(tool && tool !== "keywords");
  els.runAll.hidden = Boolean(tool);
  for (const button of $$("[data-action]")) {
    button.hidden = Boolean(tool && button.dataset.action !== tool);
    button.classList.toggle("btn-primary", Boolean(tool));
    button.classList.toggle("btn-outline", !tool);
  }
  for (const link of $$("#analysis-tools a")) {
    if (link.hash === `#${tool || "analysis"}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  setView(tool || "all");
  updateAnalysisHeader();
  updateStaleBanner();
  window.scrollTo({ top: 0, behavior: "instant" });
}

function navigateTo(section) {
  const hash = `#${section}`;
  if (location.hash === hash) renderPage();
  else location.hash = hash;
}

/* ---------- Events ---------- */
function bindEvents() {
  // View tabs
  for (const tab of $$(".view-tab")) {
    tab.addEventListener("click", () => setView(tab.dataset.view));
  }

  // Top-K segmented pills
  for (const btn of $$("#top-k-group button")) {
    btn.addEventListener("click", () => selectTopK(btn.dataset.topk, true));
  }

  // Analysis actions
  els.runAll.addEventListener("click", runAll);
  els.rerunStale.addEventListener("click", runCurrentAnalysis);
  for (const btn of $$("[data-action]")) {
    btn.addEventListener("click", () => runOne(btn.dataset.action, { focusTab: true, saveAfter: true }));
  }
  for (const btn of $$("[data-rerun]")) {
    btn.addEventListener("click", () => runOne(btn.dataset.rerun, { saveAfter: true }));
  }
  els.copyReport.addEventListener("click", () => copyText(
    buildMarkdownReport(), currentAnalysisTool() ? "工具结果" : "完整分析报告",
  ));

  // Textarea input & shortcuts
  els.input.addEventListener("input", () => {
    if (state.fulltextTerms) {
      state.fulltextTerms = null;
      state.fulltextInput = null;
      resetAllResults();
    }
    updateCounters();
    if (state.loadedPaper && els.input.value.trim() !== state.loadedPaper.abstract.trim()) {
      state.loadedPaper = null;
      renderSourceBanner();
    }
    if (!els.input.value.trim()) {
      resetAllResults();
    } else {
      updateStaleBanner();
      updateAnalysisHeader();
      renderQuickSearchChips();
    }
  });
  els.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      runCurrentAnalysis();
    }
  });
  els.clearBtn.addEventListener("click", () => {
    els.input.value = "";
    state.loadedPaper = null;
    state.fulltextTerms = null;
    state.fulltextInput = null;
    updateCounters();
    renderSourceBanner();
    resetAllResults();
    els.input.focus();
  });

  // Inline paper picker
  els.pickerInput.addEventListener("input", runInlinePicker);
  els.pickerInput.addEventListener("focus", () => {
    if (els.pickerInput.value.trim() && els.pickerDropdown.children.length) {
      els.pickerDropdown.hidden = false;
      els.pickerInput.setAttribute("aria-expanded", "true");
    }
  });
  els.pickerInput.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closePickerDropdown();
    if (event.key === "Enter") {
      event.preventDefault();
      const q = els.pickerInput.value.trim();
      if (q) {
        closePickerDropdown();
        openLibraryModal(q);
      }
    }
  });
  els.pickerClear.addEventListener("click", () => {
    els.pickerInput.value = "";
    els.pickerClear.hidden = true;
    closePickerDropdown();
    els.pickerInput.focus();
  });
  document.addEventListener("click", (event) => {
    if (!els.pickerWrap.contains(event.target)) closePickerDropdown();
  });

  // Random paper & library modal triggers
  els.randomBtn.addEventListener("click", loadRandomPaper);
  $("#open-library").addEventListener("click", () => openLibraryModal());
  $("#open-library-nav").addEventListener("click", () => openLibraryModal());
  $("#close-library").addEventListener("click", () => els.libraryModal.close());
  els.libraryModal.addEventListener("click", (event) => {
    if (event.target === els.libraryModal) els.libraryModal.close();
  });

  // Library modal filters
  els.libraryQuery.addEventListener("input", () => {
    els.libraryQueryClear.hidden = !els.libraryQuery.value.trim();
    debouncedLibraryBrowse();
  });
  els.libraryQueryClear.addEventListener("click", () => {
    els.libraryQuery.value = "";
    els.libraryQueryClear.hidden = true;
    runLibraryBrowse(true);
    els.libraryQuery.focus();
  });
  for (const btn of $$("#library-split-tabs button")) {
    btn.addEventListener("click", () => {
      state.library.split = btn.dataset.split;
      for (const b of $$("#library-split-tabs button")) {
        b.setAttribute("aria-pressed", String(b === btn));
      }
      runLibraryBrowse(true);
    });
  }
  els.libraryDiscipline.addEventListener("change", () => runLibraryBrowse(true));
  els.libraryOnlyCls.addEventListener("change", () => {
    if (state.stats) {
      populateDisciplineSelect(els.libraryDiscipline, state.stats, "count", els.libraryOnlyCls.checked);
    }
    runLibraryBrowse(true);
  });
  els.libraryLoadMore.addEventListener("click", () => runLibraryBrowse(false));

  // Search section
  els.searchForm.addEventListener("submit", (event) => {
    event.preventDefault();
    runSearch(true);
  });
  els.query.addEventListener("input", () => {
    els.queryClear.hidden = !els.query.value.trim();
  });
  els.queryClear.addEventListener("click", () => {
    els.query.value = "";
    els.queryClear.hidden = true;
    els.query.focus();
  });
  els.filter.addEventListener("change", () => {
    if (els.query.value.trim()) runSearch(true);
  });
  els.searchFromKw.addEventListener("click", () => {
    const terms = currentResult("keywords")?.items?.map((i) => i.term).join(" ");
    if (terms) runSearchWith(terms);
  });
  els.loadMore.addEventListener("click", () => runSearch(false));

  // History & Theme
  els.clearHistory.addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    localStorage.removeItem(LEGACY_HISTORY_KEY);
    renderHistory();
    toast("已清空本地分析历史");
  });
  $("#theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("theme", next);
  });

  window.addEventListener("hashchange", renderPage);
}

function setupSamplePreview(samples) {
  if (!samples.length) return;
  let index = 0;
  const show = () => {
    const sample = samples[index];
    $("#sample-id").textContent = `CSL 已有摘要 · ${sample.source_key}`;
    $("#sample-title").textContent = sample.title;
    $("#sample-excerpt").textContent = sample.abstract;
  };
  show();
  $("#sample-preview").hidden = false;
  $("#next-sample").hidden = samples.length < 2;
  $("#next-sample").addEventListener("click", () => {
    index = (index + 1) % samples.length;
    show();
  });
  $("#run-sample").addEventListener("click", () => {
    const sample = samples[index];
    const text = els.input.value.trim();
    if (text && text !== sample.abstract && text !== state.loadedPaper?.abstract &&
        !confirm("载入样例会替换分析区中手动输入的摘要。继续吗？")) return;
    if (matchMedia("(max-width: 960px)").matches) {
      window.addEventListener("hashchange", () => {
        const top = $(".results-card").getBoundingClientRect().top + scrollY;
        window.scrollTo({ top: top - $(".topbar").offsetHeight - 12, behavior: "instant" });
      }, { once: true });
    }
    navigateTo("analysis");
    loadPaper(sample, true);
  });
}

/* ---------- Boot ---------- */
async function initialize() {
  bindEvents();
  renderPage();
  updateCounters();
  renderQuickSearchChips();
  renderHistory();

  const setStatus = (text, cls) => {
    els.serviceState.className = "service " + cls;
    els.serviceState.lastElementChild.textContent = text;
  };

  try {
    const { data: health } = await apiGet("health");
    const ready = Object.values(health).every(Boolean);
    setStatus(ready ? "本地服务已就绪" : "模型或语料待准备", ready ? "ok" : "bad");
  } catch {
    setStatus("本地服务连接失败", "bad");
    return;
  }

  // Load samples & stats in parallel
  const [samplesRes, statsRes] = await Promise.allSettled([
    apiGet("samples"),
    apiGet("stats"),
  ]);

  if (samplesRes.status === "fulfilled") {
    state.samples = samplesRes.value.data.items || [];
    setupSamplePreview(state.samples);
    els.sampleChips.replaceChildren(
      ...state.samples.map((sample) => {
        const chip = el("button", "chip", sample.discipline);
        chip.type = "button";
        chip.dataset.key = sample.source_key;
        chip.title = `${sample.source_key} · ${sample.title}`;
        chip.addEventListener("click", () => {
          loadPaper(sample, false);
          toast(`已载入测试样例 ${sample.source_key}（${sample.discipline}）`);
        });
        return chip;
      }),
    );
  }

  if (statsRes.status === "fulfilled") {
    const stats = statsRes.value.data;
    state.stats = stats;
    $("#stat-total").textContent = `${formatNumber(stats.total)} 篇`;
    $("#stat-indexed").textContent = `${formatNumber(stats.indexed_total)} 篇`;
    $("#stat-cls-count").textContent = `${(stats.classification_disciplines || []).length} 个学科`;
    const categoryCount = stats.classification_category_count;
    if (categoryCount) $("#stat-cls-categories").textContent = `覆盖 ${categoryCount} 个门类`;

    populateDisciplineSelect(els.filter, stats, "indexed_count");
    populateDisciplineSelect(els.libraryDiscipline, stats, "count");
  }
}

initialize();
