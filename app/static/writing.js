(() => {
  const abstract = $("#writing-abstract");
  const reference = $("#writing-original-title");
  const draft = $("#writing-draft-title");
  const titleStatus = $("#writing-title-status");
  const reviewResults = $("#writing-review-results");
  const generate = $("#writing-generate");
  const review = $("#writing-review");
  const copy = $("#writing-copy");
  const upload = $("#writing-file");
  const checkFile = $("#writing-check-file");
  const repairFile = $("#writing-repair-file");
  const fileStatus = $("#writing-file-status");
  const issues = $("#writing-issues");
  const docxType = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
  let formatReport = null;
  let processingFile = false;

  function abstractChanged() {
    $("#writing-count").textContent = abstract.value.length + " / 1600 字符";
    titleStatus.textContent = draft.value.trim() ? "摘要已修改，可重新拟题或继续编辑草稿。" : "";
    reviewResults.hidden = true;
    reviewResults.replaceChildren();
  }

  $("#writing").addEventListener("writing-draft", ({ detail }) => {
    abstract.value = detail.text;
    reference.value = detail.reference;
    draft.value = detail.title;
    copy.disabled = false;
    abstractChanged();
    titleStatus.textContent = "已带入生成标题，可以直接修改或复制。";
  });

  abstract.addEventListener("input", abstractChanged);
  draft.addEventListener("input", () => { copy.disabled = !draft.value.trim(); });
  copy.addEventListener("click", () => copyText(draft.value.trim(), "草稿标题"));

  $("#writing-import").addEventListener("click", () => {
    const text = els.input.value.trim();
    if (!text) {
      toast("请先在摘要分析区输入摘要或载入一篇论文");
      return;
    }
    abstract.value = text;
    reference.value = state.loadedPaper?.abstract.trim() === text ? state.loadedPaper.title : "";
    abstractChanged();
    abstract.focus();
  });

  generate.addEventListener("click", async () => {
    const text = abstract.value.trim();
    if (!text) {
      titleStatus.textContent = "请先填写论文摘要。";
      return;
    }
    const previousDraft = draft.value;
    generate.disabled = true;
    titleStatus.textContent = "正在根据摘要拟题…";
    try {
      const { data } = await apiPost("title", { text });
      if (abstract.value.trim() !== text) return;
      if (draft.value !== previousDraft) {
        titleStatus.textContent = "草稿已手动修改，当前编辑内容已保留。";
        return;
      }
      draft.value = data.title;
      copy.disabled = !draft.value.trim();
      titleStatus.textContent = data.truncated
        ? "摘要超过模型输入上限，拟题使用了摘要前部。请对照原文核对。"
        : "已生成草稿。可对照当前标题直接修改。";
    } catch (error) {
      if (abstract.value.trim() === text) titleStatus.textContent = error.message;
    } finally {
      generate.disabled = false;
    }
  });

  review.addEventListener("click", async () => {
    const text = abstract.value.trim();
    reviewResults.hidden = false;
    if (!text) {
      reviewResults.textContent = "请先填写论文摘要。";
      return;
    }
    review.disabled = true;
    reviewResults.textContent = "正在检查摘要…";
    try {
      const { data } = await apiPost("writing/review", { text });
      if (abstract.value.trim() !== text) return;
      const list = el("ul");
      for (const item of data.structure) {
        list.append(el("li", "", item.label + " · " + (item.found ? "检测到相关表述" : item.suggestion)));
      }
      const keywords = el("div", "writing-actions");
      keywords.append(el("span", "writing-note", "候选关键词"));
      if (!data.keywords.length) keywords.append(el("span", "writing-note", "未提取到有效词"));
      for (const { term } of data.keywords) {
        const link = el("a", "", term);
        link.href = "#retrieval";
        link.addEventListener("click", (event) => {
          event.preventDefault();
          jumpToSearch(term);
        });
        keywords.append(link);
      }
      reviewResults.replaceChildren(
        el("h3", "", "摘要自查"),
        el("p", "writing-note", data.length + " 字符（不含空白），" + data.sentences + " 个语句片段。结构提示根据常见措辞判断。"),
        list,
        keywords,
      );
    } catch (error) {
      if (abstract.value.trim() === text) reviewResults.textContent = error.message;
    } finally {
      review.disabled = false;
    }
  });

  function updateFileButtons() {
    upload.disabled = processingFile;
    checkFile.disabled = processingFile || !upload.files.length;
    repairFile.disabled = processingFile || !formatReport?.issues.length;
  }

  upload.addEventListener("change", () => {
    formatReport = null;
    fileStatus.textContent = "";
    issues.replaceChildren();
    issues.hidden = true;
    updateFileButtons();
  });

  async function processFile(repair) {
    const file = upload.files[0];
    if (!file) return;
    if (!/\.docx$/i.test(file.name) || file.size > 10 * 1024 * 1024) {
      fileStatus.textContent = "请选择不超过 10 MB 的 .docx 文件。";
      return;
    }
    processingFile = true;
    updateFileButtons();
    fileStatus.textContent = repair ? "正在准备修订副本…" : "正在检查格式…";
    try {
      const response = await fetch("/api/writing/format" + (repair ? "?repair=true" : ""), {
        method: "POST", headers: { "Content-Type": docxType }, body: file,
      });
      if (!response.ok) {
        const error = await response.json();
        throw new Error(typeof error.detail === "string" ? error.detail : "无法处理文档。");
      }
      if (repair) {
        const url = URL.createObjectURL(await response.blob());
        const link = el("a");
        link.href = url;
        link.download = file.name.replace(/\.docx$/i, "") + "-格式修订.docx";
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        fileStatus.textContent = "已生成修订副本。可以重新上传副本复查。";
        return;
      }
      formatReport = await response.json();
      const count = formatReport.issues.length;
      fileStatus.textContent = "检查 " + formatReport.checked + " 段，发现 " + count + " 段可修订，跳过 "
        + formatReport.skipped + " 段未纳入规则的正文层段落。" + (count > 100 ? " 显示前 100 段。" : "")
        + (formatReport.checked ? "" : " 可在 Word 中为正文或标题应用对应段落样式后重试。");
      issues.replaceChildren(...formatReport.issues.slice(0, 100).map((item) => el(
        "li", "", "文档第 " + item.paragraph + " 段 · " + item.role + " · " + item.excerpt + " — " + item.changes.join("、"),
      )));
      issues.hidden = !count;
    } catch (error) {
      if (!repair) {
        formatReport = null;
        issues.replaceChildren();
        issues.hidden = true;
      }
      fileStatus.textContent = error.message;
    } finally {
      processingFile = false;
      updateFileButtons();
    }
  }

  checkFile.addEventListener("click", () => processFile(false));
  repairFile.addEventListener("click", () => processFile(true));
})();
