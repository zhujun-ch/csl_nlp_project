(() => {
  const input = $("#full-input");
  const file = $("#full-file");
  const status = $("#full-status");
  const run = $("#full-run");
  let result = null;

  function reset() {
    result = null;
    state.fulltextInput = null;
    status.textContent = "";
    $("#full-result").hidden = true;
    $("#full-empty").hidden = false;
    $("#full-count").textContent = formatNumber(input.value.length) + " / 100,000 字符";
  }

  function busy(active, message) {
    for (const control of $$("#fulltext input, #fulltext button, #fulltext textarea")) {
      control.disabled = active;
    }
    status.textContent = message;
  }

  async function importText(source) {
    if (input.value.trim() && !confirm("导入后会替换当前全文和生成结果，继续吗？")) return;
    busy(true, "正在读取正文…");
    try {
      let text;
      if (source) {
        if (!/\.(pdf|docx)$/i.test(source.name) || source.size > 10 * 1024 * 1024) {
          throw new Error("请选择 10 MB 以内的 .docx 或文字版 PDF。");
        }
        const type = /\.pdf$/i.test(source.name) ? "application/pdf"
          : "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
        const response = await fetch("/api/document", {
          method: "POST", headers: { "Content-Type": type }, body: source,
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail);
        text = data.text;
      } else {
        const response = await fetch("/static/example.txt");
        if (!response.ok) throw new Error("示例正文加载失败。");
        text = await response.text();
      }
      input.value = text;
      reset();
      busy(false, source ? "已读取 " + source.name + "，请校对后生成摘要。" : "已载入根据本项目实验结果编写的示例正文。");
    } catch (error) {
      busy(false, error.message);
    }
  }

  input.addEventListener("input", reset);
  file.addEventListener("change", () => {
    const source = file.files[0];
    file.value = "";
    if (source) importText(source);
  });
  $("#full-example").addEventListener("click", () => importText(null));
  $("#full-clear").addEventListener("click", () => {
    input.value = "";
    reset();
    input.focus();
  });
  run.addEventListener("click", async () => {
    const text = input.value.trim();
    if (!text || text.length > 100000) {
      status.textContent = text ? "正文超过 10 万字符，请分段处理。" : "请导入文档或粘贴论文正文。";
      return;
    }
    reset();
    busy(true, "正在选取正文关键句和关键词…");
    try {
      const { data } = await apiPost("summarize", { text });
      result = data;
      $("#full-summary").textContent = data.summary;
      $("#full-sources").textContent = data.source_sections?.length
        ? "选句章节 · " + data.source_sections.join(" / ") : "";
      $("#full-meta").textContent = "正文 " + formatNumber(data.body_length) + " 字符 → 摘要 "
        + data.summary.length + " 字符" + (data.excluded.length ? " · 已排除" + data.excluded.join("、") : "");
      const terms = $("#full-terms");
      terms.replaceChildren(...data.keywords.map(({ term }) => {
        const button = el("button", "chip", term);
        button.type = "button";
        button.addEventListener("click", () => jumpToSearch(term));
        return button;
      }));
      if (!data.keywords.length) terms.textContent = "没有合适的候选词。";
      $("#full-empty").hidden = true;
      $("#full-result").hidden = false;
      busy(false, "已生成。请对照正文核对关键数据和上下文。");
      if (location.hash === "#fulltext" && matchMedia("(max-width: 960px)").matches) {
        const top = $("#full-output").getBoundingClientRect().top + scrollY;
        window.scrollTo({ top: top - $(".topbar").offsetHeight - 12, behavior: "instant" });
      }
    } catch (error) {
      busy(false, error.message);
    }
  });
  $("#full-copy").addEventListener("click", () => copyText(result.summary, "摘要"));
  $("#full-continue").addEventListener("click", () => {
    const previous = els.input.value.trim();
    if (previous && previous !== result.summary && !state.loadedPaper && !state.fulltextTerms &&
        !confirm("继续将替换分析区中手动输入的摘要，是否继续？")) return;
    resetAllResults();
    state.loadedPaper = null;
    state.fulltextTerms = result.keywords;
    state.fulltextInput = input.value.trim();
    els.input.value = result.summary;
    renderSourceBanner();
    updateCounters();
    navigateTo("analysis");
    runAll();
  });
})();
