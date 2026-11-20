"use strict";

const state = {
  deckId: null,
  cards: [],
  queue: [],
  current: null,
  revealed: false,
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* ignore */ }
    throw new Error(detail);
  }
  if (res.status === 204) return null;
  return res.json();
}

function setStatus(el, msg, kind = "") {
  el.textContent = msg;
  el.className = `status ${kind}`;
}

/* ------------------------------------------------------------------ tabs */
function initTabs() {
  $$("#tabs .tab").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn));
    btn.addEventListener("keydown", (e) => {
      const tabs = $$("#tabs .tab");
      const idx = tabs.indexOf(btn);
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const next = tabs[(idx + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
        next.focus();
        activateTab(next);
      }
    });
  });
}

function activateTab(btn) {
  $$("#tabs .tab").forEach((b) => {
    const active = b === btn;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${btn.dataset.tab}`));
  if (btn.dataset.tab === "decks") loadDecks();
  if (btn.dataset.tab === "study") loadStudyDeckOptions();
  if (btn.dataset.tab === "settings") loadSettings();
}

/* -------------------------------------------------------------- generate */
function initGenerate() {
  $("#uploadBtn").addEventListener("click", uploadDeck);
  $("#generateBtn").addEventListener("click", generateCards);
  $("#acceptAll").addEventListener("click", () => bulkAction("accept"));
  $("#deleteUnverified").addEventListener("click", () => bulkAction("delete_unverified"));
  $("#pageFilter").addEventListener("input", applyCardFilters);
}

async function bulkAction(action) {
  if (!state.deckId) return;
  try {
    const data = await api(`/api/decks/${state.deckId}/cards/bulk`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action }),
    });
    await reloadCards();
    if (action === "delete_unverified" && data.affected === 0) {
      alert("No unverified cards to delete.");
    }
  } catch (err) {
    alert(err.message);
  }
}

function applyCardFilters() {
  const page = Number($("#pageFilter").value || 0);
  $$(".flash-item", $("#cardList")).forEach((item) => {
    const show = !page || Number(item.dataset.page) === page;
    item.classList.toggle("hidden", !show);
  });
}

async function reloadCards() {
  if (!state.deckId) return;
  const data = await api(`/api/decks/${state.deckId}`);
  state.cards = data.cards;
  renderCards(data.cards);
  renderPageSummary(data.pages);
}

function renderPageSummary(pages) {
  const el = $("#pageSummary");
  if (!pages || !pages.length) {
    el.innerHTML = "";
    return;
  }
  const uncovered = pages.filter((p) => p.quality === "good" && p.cards === 0).length;
  const skipped = pages.filter((p) => p.quality !== "good").length;
  const chips = pages
    .map(
      (p) =>
        `<span class="pchip ${p.quality}" title="${esc(p.preview.slice(0, 200))}">p${p.page_no} · ${p.cards} card${p.cards === 1 ? "" : "s"}</span>`
    )
    .join("");
  el.innerHTML = `
    <div class="page-summary-line">${pages.length} pages · ${skipped} skipped (no/scant text) · ${uncovered} good pages with no cards</div>
    <div class="pchips">${chips}</div>`;
}

async function uploadDeck() {
  const fileInput = $("#file");
  const status = $("#uploadStatus");
  const file = fileInput.files?.[0];
  if (!file) return setStatus(status, "Choose a PDF or PPTX file first.", "error");

  const form = new FormData();
  form.append("file", file);
  const name = $("#deckName").value.trim();
  if (name) form.append("name", name);
  form.append("approach", $("#approach").value);
  form.append("cards_per_page", $("#cardsPerPage").value);

  $("#uploadBtn").disabled = true;
  setStatus(status, "Uploading and extracting text…");
  try {
    const data = await api("/api/decks", { method: "POST", body: form });
    state.deckId = data.deck.id;
    renderPages(data.pages);
    $("#extractResult").classList.remove("hidden");
    $("#cardReview").classList.add("hidden");
    $("#genReport").classList.add("hidden");
    setStatus(status, `Uploaded “${data.deck.name}”.`, "ok");
  } catch (err) {
    setStatus(status, err.message, "error");
  } finally {
    $("#uploadBtn").disabled = false;
  }
}

function renderPages(pages) {
  $("#pageList").innerHTML = pages
    .map(
      (p) => `
      <div class="page-item">
        <div class="page-head">
          <span>Page ${p.page_no}</span>
          <span><span class="badge ${esc(p.quality)}">${esc(p.quality)}</span> · ${p.chars} chars</span>
        </div>
        <div class="page-preview">${esc(p.preview) || "<em>(no extractable text)</em>"}</div>
      </div>`
    )
    .join("");
}

async function generateCards() {
  if (!state.deckId) return;
  const status = $("#generateStatus");
  const hasCards = state.cards && state.cards.length > 0;
  let replace = true;
  if (hasCards) {
    replace = confirm(
      "This deck already has cards. Replacing them removes existing cards and their study history.\n\n" +
        "OK = replace, Cancel = add new cards alongside the existing ones."
    );
  }
  $("#generateBtn").disabled = true;
  setStatus(status, "Generating flashcards… this can take a while with the LLM.");
  try {
    const data = await api(`/api/decks/${state.deckId}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        approach: $("#approach").value,
        cards_per_page: Number($("#cardsPerPage").value),
        replace_existing: replace,
      }),
    });
    state.cards = data.cards;
    renderReport(data.report);
    renderCards(data.cards);
    $("#genReport").classList.remove("hidden");
    $("#cardReview").classList.remove("hidden");
    const ok = data.report.accepted;
    const bad = data.report.rejected;
    setStatus(status, `Generated ${ok} supported card(s)${bad ? `, rejected ${bad} as unsupported` : ""}.`, "ok");
    reloadCards();
  } catch (err) {
    setStatus(status, err.message, "error");
  } finally {
    $("#generateBtn").disabled = false;
  }
}

function renderReport(report) {
  const items = [
    ["Approach", report.label || report.approach],
    ["Pages", report.pages],
    ["Segments", report.segments],
    ["Useful segments", report.useful_segments],
    ["Accepted", report.accepted],
    ["Rejected", report.rejected],
    ["Classifier", report.classifier_mode],
    ["Embeddings", report.embeddings ? "on" : "off"],
    ["Duration", `${report.duration_s ?? "–"}s`],
  ];
  $("#reportBody").innerHTML = `
    <div class="report-grid">
      ${items.map(([k, v]) => `<div class="report-item"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("")}
    </div>
    ${report.notes?.length ? `<ul class="report-notes">${report.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>` : ""}
  `;
}

function renderCards(cards) {
  const container = $("#cardList");
  if (!cards.length) {
    container.innerHTML = `<p class="hint">No cards were generated for this deck.</p>`;
    return;
  }
  container.innerHTML = cards.map(cardHtml).join("");
  $$(".chip", container).forEach((btn) => {
    btn.addEventListener("click", () => handleCardAction(btn));
  });
}

function cardHtml(card) {
  const sim = (card.similarity ?? 0).toFixed(2);
  return `
    <div class="flash-item ${card.status === "unverified" ? "unverified" : ""}" data-id="${card.id}" data-page="${card.page_no}">
      <div class="flash-top">
        <span>Page ${card.page_no} · ${esc(card.kind)}${card.status === "unverified" ? " · UNVERIFIED" : ""}</span>
        <span class="sim">support ${sim}</span>
      </div>
      <p class="flash-q" contenteditable="true" data-field="question">${esc(card.question)}</p>
      <p class="flash-a" contenteditable="true" data-field="answer">${esc(card.answer)}</p>
      ${card.source_text ? `<div class="flash-source">${esc(card.source_text.slice(0, 300))}</div>` : ""}
      <div class="flash-actions">
        <button class="chip" data-action="save">Save edits</button>
        ${card.status === "unverified" ? `<button class="chip" data-action="accept">Accept anyway</button>` : ""}
        <button class="chip danger" data-action="delete">Delete</button>
      </div>
    </div>`;
}

async function handleCardAction(btn) {
  const item = btn.closest(".flash-item");
  const id = item.dataset.id;
  const action = btn.dataset.action;
  try {
    if (action === "delete") {
      await api(`/api/cards/${id}`, { method: "DELETE" });
      item.remove();
      return;
    }
    if (action === "save") {
      const question = $('[data-field="question"]', item).textContent.trim();
      const answer = $('[data-field="answer"]', item).textContent.trim();
      const card = await api(`/api/cards/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, answer }),
      });
      item.outerHTML = cardHtml(card);
      rebindCard(item);
      return;
    }
    if (action === "accept") {
      const card = await api(`/api/cards/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: "accepted" }),
      });
      item.outerHTML = cardHtml(card);
      rebindCard(item);
    }
  } catch (err) {
    alert(err.message);
  }
}

function rebindCard(node) {
  const fresh = $(`[data-id="${node.dataset.id}"]`, $("#cardList"));
  if (fresh) $$(".chip", fresh).forEach((b) => b.addEventListener("click", () => handleCardAction(b)));
}

/* ----------------------------------------------------------------- decks */
async function loadDecks() {
  const container = $("#deckList");
  container.innerHTML = `<p class="hint">Loading…</p>`;
  try {
    const decks = await api("/api/decks");
    if (!decks.length) {
      container.innerHTML = `<p class="hint">No decks yet. Upload slides in the Generate tab.</p>`;
      return;
    }
    container.innerHTML = decks
      .map(
        (d) => `
      <div class="deck" data-id="${d.id}">
        <h3>${esc(d.name)}</h3>
        <div class="deck-meta">${esc(d.source_name)} · ${esc(d.approach)}</div>
        <div class="deck-meta">${d.card_count} cards · ${d.unverified_count} unverified · ${d.page_count} pages</div>
        <div class="deck-meta">${d.stats.due} due today</div>
        <div class="deck-actions">
          <button class="chip" data-act="study">Study</button>
          <button class="chip" data-act="open">View cards</button>
          <button class="chip" data-act="export-csv">Export CSV</button>
          <button class="chip" data-act="export-anki">Export Anki</button>
          <button class="chip" data-act="rename">Rename</button>
          <button class="chip danger" data-act="delete">Delete</button>
        </div>
      </div>`
      )
      .join("");
    $$(".deck .chip", container).forEach((btn) =>
      btn.addEventListener("click", () => deckAction(btn.closest(".deck").dataset.id, btn.dataset.act))
    );
  } catch (err) {
    container.innerHTML = `<p class="status error">${esc(err.message)}</p>`;
  }
}

async function deckAction(deckId, action) {
  if (action === "export-csv" || action === "export-anki") {
    const suffix = action === "export-csv" ? "export.csv" : "export.anki.txt";
    window.location.href = `/api/decks/${deckId}/${suffix}`;
    return;
  }
  if (action === "study") {
    $$("#tabs .tab").find((b) => b.dataset.tab === "study").click();
    await loadStudyDeckOptions(deckId);
    startStudy();
    return;
  }
  if (action === "open") {
    const data = await api(`/api/decks/${deckId}`);
    state.deckId = deckId;
    $$("#tabs .tab").find((b) => b.dataset.tab === "generate").click();
    $("#extractResult").classList.add("hidden");
    $("#genReport").classList.add("hidden");
    renderCards(data.cards);
    renderPageSummary(data.pages);
    $("#cardReview").classList.remove("hidden");
    return;
  }
  if (action === "rename") {
    const name = prompt("New deck name:");
    if (!name) return;
    await api(`/api/decks/${deckId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    loadDecks();
    return;
  }
  if (action === "delete") {
    if (!confirm("Delete this deck and all its cards? This cannot be undone.")) return;
    await api(`/api/decks/${deckId}`, { method: "DELETE" });
    loadDecks();
  }
}

/* ----------------------------------------------------------------- study */
async function loadStudyDeckOptions(selectId = null) {
  const select = $("#studyDeck");
  try {
    const decks = await api("/api/decks");
    select.innerHTML = decks
      .map((d) => `<option value="${d.id}">${esc(d.name)} (${d.stats.due} due)</option>`)
      .join("");
    if (selectId) select.value = selectId;
  } catch (err) {
    setStatus($("#studyStatus"), err.message, "error");
  }
}

function initStudy() {
  $("#startStudy").addEventListener("click", startStudy);
  $("#flashcard").addEventListener("click", revealCard);
  $("#flashcard").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      revealCard();
    }
  });
  document.addEventListener("keydown", (e) => {
    if (!state.revealed || !state.current) return;
    const active = document.activeElement;
    if (active && active.tagName === "INPUT") return;
    const map = { 1: "again", 2: "hard", 3: "good", 4: "easy" };
    if (map[e.key]) gradeCard(map[e.key]);
  });
  $$("#gradeRow .grade").forEach((btn) =>
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      gradeCard(btn.dataset.grade);
    })
  );
}

async function startStudy() {
  const deckId = $("#studyDeck").value;
  if (!deckId) return setStatus($("#studyStatus"), "No decks available.", "error");
  try {
    const data = await api(`/api/decks/${deckId}/study`);
    state.queue = data.cards;
    state.deckId = deckId;
    $("#studyArea").classList.remove("hidden");
    if (!state.queue.length) {
      setStatus($("#studyStatus"), "Nothing due right now — come back later!", "ok");
      $("#flashcard").classList.add("hidden");
      $("#gradeRow").classList.add("hidden");
      return;
    }
    setStatus($("#studyStatus"), "", "");
    $("#flashcard").classList.remove("hidden");
    showNextCard();
  } catch (err) {
    setStatus($("#studyStatus"), err.message, "error");
  }
}

function showNextCard() {
  state.revealed = false;
  $("#flashcard").classList.remove("flipped");
  $("#gradeRow").classList.add("hidden");
  if (!state.queue.length) {
    $("#fcQuestion").textContent = "Session complete 🎉";
    $("#fcAnswer").textContent = "You reviewed every due card in this deck.";
    $("#fcKind").textContent = "done";
    $("#fcSource").textContent = "";
    $("#studyProgress").textContent = "0 remaining";
    return;
  }
  const card = state.queue[0];
  state.current = card;
  $("#fcKind").textContent = card.kind;
  $("#fcQuestion").textContent = card.question;
  $("#fcAnswer").textContent = card.answer;
  $("#fcSource").textContent = `Page ${card.page_no}${card.source_text ? "\n" + card.source_text.slice(0, 400) : ""}`;
  $("#studyProgress").textContent = `${state.queue.length} remaining`;
}

function revealCard() {
  if (state.revealed || !state.current) return;
  state.revealed = true;
  $("#flashcard").classList.add("flipped");
  $("#gradeRow").classList.remove("hidden");
}

async function gradeCard(grade) {
  if (!state.current || !state.revealed) return;
  try {
    const data = await api(`/api/cards/${state.current.id}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ grade }),
    });
    $("#studyStats").textContent = `${data.stats.reviewed} reviewed · ${data.stats.due} due`;
    state.queue.shift();
    showNextCard();
  } catch (err) {
    alert(err.message);
  }
}

/* -------------------------------------------------------------- settings */
async function loadSettings() {
  try {
    const [s, health] = await Promise.all([api("/api/settings"), api("/api/health")]);
    $("#setUrl").value = s.llm_base_url || "";
    $("#setModel").value = s.llm_model || "";
    $("#setKey").placeholder = s.llm_api_key_set ? `key set (${s.llm_api_key_hint}) — leave blank to keep` : "not set";
    $("#sysStatus").innerHTML = `
      <div><span>LLM endpoint</span><span><span class="dot ${s.llm_model ? "on" : "off"}"></span>${esc(s.llm_model || "not set")}</span></div>
      <div><span>API key</span><span><span class="dot ${s.llm_api_key_set ? "on" : "off"}"></span>${s.llm_api_key_set ? "configured" : "missing"}</span></div>
      <div><span>Embeddings</span><span><span class="dot ${health.embeddings_available ? "on" : "off"}"></span>${health.embeddings_available ? "available" : "TF-IDF only"}</span></div>
      <div><span>Verification thresholds</span><span>TF-IDF ≥ ${s.tfidf_min_similarity} · embed ≥ ${s.embed_min_similarity}</span></div>
      <div><span>OCR fallback</span><span>${s.enable_ocr ? "on" : "off (out of scope)"}</span></div>
    `;
  } catch (err) {
    setStatus($("#settingsStatus"), err.message, "error");
  }
}

function initSettings() {
  $("#saveSettings").addEventListener("click", async () => {
    const status = $("#settingsStatus");
    const body = { llm_base_url: $("#setUrl").value, llm_model: $("#setModel").value };
    const key = $("#setKey").value.trim();
    if (key) body.llm_api_key = key;
    try {
      await api("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      $("#setKey").value = "";
      setStatus(status, "Settings saved for this session.", "ok");
      loadSettings();
    } catch (err) {
      setStatus(status, err.message, "error");
    }
  });
}

/* ------------------------------------------------------------------ boot */
initTabs();
initGenerate();
initStudy();
initSettings();
$("#refreshDecks").addEventListener("click", loadDecks);
$("#importCsv").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    const data = await api("/api/decks/import", { method: "POST", body: form });
    await loadDecks();
    alert(`Imported ${data.imported} card(s) into "${data.deck.name}".`);
  } catch (err) {
    alert(err.message);
  } finally {
    e.target.value = "";
  }
});
