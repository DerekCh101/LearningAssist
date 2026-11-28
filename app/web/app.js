"use strict";

/* ==========================================================================
   LearningAssist frontend
   Talks to the local server's JSON API. No analytics, no tracking.
   ========================================================================== */

const state = {
  deckId: null,
  deckName: "",
  cards: [],
  queue: [],
  sessionTotal: 0,
  current: null,
  revealed: false,
  // Card height mode: false = normal card, true = expanded page reading.
  cardExpanded: false,
  // Session order, and where the learner is in it.
  session: [],
  index: 0,
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

/* ---------- helpers ---------- */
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
      if (body.detail) {
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch { /* keep the status text */ }
    throw new Error(detail);
  }
  if (res.status === 204) return null;
  return res.json();
}

function setStatus(el, msg, kind = "") {
  if (!el) return;
  el.textContent = msg;
  el.className = `status ${kind}`;
}

let toastTimer = null;
function toast(msg, kind = "ok") {
  const el = $("#toast");
  if (!el) return;
  el.textContent = msg;
  el.className = `toast show ${kind === "error" ? "error" : ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.className = "toast";
  }, 3600);
}

const APPROACH_HINTS = {
  approach1:
    "Rules only — finds definitions, formulas and examples with plain pattern matching. No AI service needed, works fully offline.",
  approach2:
    "An AI reads each page and writes questions, then every answer is checked against the page and unsupported ones are dropped.",
  approach3:
    "Recommended. A filter picks out the useful parts, the AI writes questions from them, duplicates are removed, and every answer is checked against its page.",
};

function friendlyError(msg) {
  if (/LLM|endpoint|502/i.test(msg)) {
    return "The AI service couldn't be reached. Check Settings, or choose the rules-only option to keep working offline.";
  }
  if (/422|extract|no extractable/i.test(msg)) {
    return "We couldn't find readable text in that file. If it's a scan or photos of slides, it isn't supported yet.";
  }
  return msg;
}

/* ---------- tabs ---------- */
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

/* ---------- create: upload ---------- */
function initGenerate() {
  $("#uploadBtn").addEventListener("click", uploadDeck);
  $("#generateBtn").addEventListener("click", () => {
    if (state.deckId) return generateCards();
    // No deck loaded: point at the unfinished list instead of doing nothing.
    toast("Pick a deck under “Continue”, or upload slides first.", "error");
    $("#unfinishedPanel")?.scrollIntoView({ behavior: "smooth", block: "start" });
  });
  $("#acceptAll").addEventListener("click", () => bulkAction("accept"));
  $("#deleteUnverified").addEventListener("click", () => bulkAction("delete_unverified"));
  $("#pageFilter").addEventListener("input", applyCardFilters);

  const approach = $("#approach");
  const hint = $("#approachHint");
  const syncHint = () => (hint.textContent = APPROACH_HINTS[approach.value] || "");
  approach.addEventListener("change", syncHint);
  syncHint();

  const drop = $("#dropzone");
  const file = $("#file");
  file.addEventListener("change", () => {
    $("#fileName").textContent = file.files?.[0]?.name || "";
  });
  ["dragenter", "dragover"].forEach((evt) =>
    drop.addEventListener(evt, (e) => {
      e.preventDefault();
      drop.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    drop.addEventListener(evt, (e) => {
      e.preventDefault();
      drop.classList.remove("dragover");
    })
  );
  drop.addEventListener("drop", (e) => {
    const dropped = e.dataTransfer?.files?.[0];
    if (!dropped) return;
    const dt = new DataTransfer();
    dt.items.add(dropped);
    file.files = dt.files;
    $("#fileName").textContent = dropped.name;
  });
}

async function uploadDeck() {
  const fileInput = $("#file");
  const status = $("#uploadStatus");
  const file = fileInput.files?.[0];
  if (!file) {
    setStatus(status, "Choose a PDF or PowerPoint file first.", "error");
    return;
  }

  const form = new FormData();
  form.append("file", file);
  const name = $("#deckName").value.trim();
  if (name) form.append("name", name);
  form.append("approach", $("#approach").value);
  form.append("cards_per_page", $("#cardsPerPage").value);

  $("#uploadBtn").disabled = true;
  setStatus(status, "Reading your slides…");
  try {
    const data = await api("/api/decks", { method: "POST", body: form });
    state.deckId = data.deck.id;
    state.deckName = data.deck.name;
    state.cards = [];
    renderPages(data.pages);
    $("#extractResult").classList.remove("hidden");
    $("#cardReview").classList.add("hidden");
    $("#genReport").classList.add("hidden");
    loadUnfinished();
    const readable = data.pages.filter((p) => p.quality !== "empty").length;
    updateNoCardsWarning(data.pages.length, 0);
    setStatus(status, `Read ${readable} page${readable === 1 ? "" : "s"} from “${data.deck.name}”.`, "ok");
    toast(`“${data.deck.name}” is saved — press “Make flashcards” for the cards.`);
  } catch (err) {
    setStatus(status, friendlyError(err.message), "error");
  } finally {
    $("#uploadBtn").disabled = false;
  }
}

function renderPages(pages) {
  const label = { good: "readable", sparse: "thin text", empty: "no text" };
  const list = $("#pageList");
  list.classList.remove("expanded");
  list.innerHTML = pages
    .map((p) => {
      const full = p.text || p.preview || "";
      const chars = full.length;
      // A page that fits the ~4-line excerpt gets no toggle: nothing to reveal.
      // Measured against the real text, since `chars` can be missing.
      const brief = chars <= 200;
      return `
      <div class="page-item ${brief ? "brief" : "collapsed"}" data-page="${p.page_no}">
        <div class="page-head">
          <span>Page ${p.page_no}</span>
          <span><span class="badge ${esc(p.quality)}">${esc(label[p.quality] || p.quality)}</span> · ${chars} characters</span>
        </div>
        <div class="page-preview">${esc(full) || "<em>(no readable text)</em>"}</div>
        ${
          brief
            ? ""
            : `<button class="page-toggle" type="button" aria-expanded="false">
          <span class="chev">▸</span>
          <span class="toggle-label">Show full text</span>
          <span class="toggle-count">(${chars} characters)</span>
        </button>`
        }
      </div>`;
    })
    .join("");

  const setOpen = (item, open) => {
    item.classList.toggle("collapsed", !open);
    item.classList.toggle("expanded", open);
    const btn = $(".page-toggle", item);
    if (btn) {
      btn.setAttribute("aria-expanded", String(open));
      $(".chev", btn).textContent = open ? "▾" : "▸";
      $(".toggle-label", btn).textContent = open ? "Hide text" : "Show full text";
    }
    list.classList.toggle("expanded", !!list.querySelector(".page-item.expanded"));
  };

  list.querySelectorAll(".page-toggle").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const item = btn.closest(".page-item");
      setOpen(item, item.classList.contains("collapsed"));
    });
  });

  // Clicking the faded text also opens it — the obvious thing to try.
  list.querySelectorAll(".page-item .page-preview").forEach((preview) => {
    preview.addEventListener("click", () => {
      const item = preview.closest(".page-item");
      setOpen(item, item.classList.contains("collapsed"));
    });
  });

  // The warning only applies to a deck that has no cards yet.
  updateNoCardsWarning(pages.length, 0);
}

/* ---------- "pages saved but no cards" warning ---------- */
function updateNoCardsWarning(pageCount, cardCount) {
  const banner = $("#noCardsWarning");
  if (!banner) return;
  if (cardCount > 0) {
    banner.className = "banner ok";
    $("#noCardsTitle").textContent = `Saved: ${cardCount} card${cardCount === 1 ? "" : "s"} from ${pageCount} page${pageCount === 1 ? "" : "s"}.`;
    $("#noCardsBody").textContent = "These are stored — you can leave this page and come back to them on the Decks tab.";
    return;
  }
  banner.className = "banner warn";
  $("#noCardsTitle").textContent =
    `${pageCount} page${pageCount === 1 ? "" : "s"} saved — no cards yet.`;
  $("#noCardsBody").textContent =
    "Your pages are stored safely, so leaving this page loses nothing. Cards are only made when you press “Make flashcards”.";
}

/* ---------- unfinished decks ---------- */
async function loadUnfinished() {
  const panel = $("#unfinishedPanel");
  if (!panel) return;
  let decks;
  try {
    decks = await api("/api/decks");
  } catch {
    panel.classList.add("hidden");
    return;
  }
  const open = (decks || []).filter(
    (d) => (d.page_count || 0) > 0 && (d.card_count || 0) + (d.unverified_count || 0) === 0
  );
  if (!open.length) {
    panel.classList.add("hidden");
    return;
  }
  $("#unfinishedList").innerHTML = open
    .slice(0, 8)
    .map(
      (d) => `
      <div class="unfinished-item">
        <div class="unfinished-main">
          <div class="unfinished-name">${esc(d.name)}</div>
          <div class="unfinished-meta">${d.page_count} page${d.page_count === 1 ? "" : "s"} saved · no cards yet</div>
        </div>
        <button class="ghost continue-deck" type="button" data-deck="${esc(d.id)}">Continue →</button>
      </div>`
    )
    .join("");
  $("#unfinishedList")
    .querySelectorAll(".continue-deck")
    .forEach((btn) => btn.addEventListener("click", () => resumeDeck(btn.dataset.deck)));
  panel.classList.remove("hidden");
}

async function resumeDeck(deckId) {
  const status = $("#uploadStatus");
  try {
    const data = await api(`/api/decks/${deckId}`);
    state.deckId = data.deck.id;
    state.deckName = data.deck.name;
    state.cards = data.cards || [];
    $("#deckName").value = data.deck.name || "";
    if (data.deck.approach) $("#approach").value = data.deck.approach;
    if (data.deck.meta && data.deck.meta.cards_per_page) $("#cardsPerPage").value = String(data.deck.meta.cards_per_page);
    renderPages(data.pages);
    $("#extractResult").classList.remove("hidden");
    updateNoCardsWarning(data.pages.length, state.cards.length);
    if (state.cards.length) {
      renderCards(state.cards);
      $("#cardReview").classList.remove("hidden");
    } else {
      $("#cardReview").classList.add("hidden");
    }
    $("#genReport").classList.add("hidden");
    setStatus(status, `Picked up “${data.deck.name}” — ${data.pages.length} pages are already saved.`, "ok");
    $("#extractResult").scrollIntoView({ behavior: "smooth", block: "start" });
    toast(`Continuing “${data.deck.name}”. Press “Make flashcards” when ready.`);
  } catch (err) {
    setStatus(status, friendlyError(err.message), "error");
  }
}

async function generateCards() {
  if (!state.deckId) return;
  const status = $("#generateStatus");
  const hasCards = state.cards && state.cards.length > 0;
  let replace = true;
  if (hasCards) {
    replace = confirm(
      "This deck already has cards.\n\n" +
        "OK = replace them (they’re regenerated fresh)\n" +
        "Cancel = add new cards alongside the existing ones"
    );
  }

  $("#generateBtn").disabled = true;
  setStatus(status, "Making flashcards… this can take a little while.");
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
    renderPageSummaryFromCards(data.cards);
    updateNoCardsWarning(data.report.pages ?? data.pages.length, data.cards.length);
    loadUnfinished();
    $("#genReport").classList.remove("hidden");
    $("#cardReview").classList.remove("hidden");
    const ok = data.report.accepted;
    const bad = data.report.rejected;
    setStatus(
      status,
      `Made ${ok} card${ok === 1 ? "" : "s"}${bad ? `, and set ${bad} aside for you to check` : ""}.`,
      "ok"
    );
    toast(`Done — ${ok} cards ready to review.`);
  } catch (err) {
    setStatus(status, friendlyError(err.message), "error");
  } finally {
    $("#generateBtn").disabled = false;
  }
}

function renderReport(report) {
  const items = [
    ["Cards accepted", report.accepted ?? 0],
    ["Set aside to check", report.rejected ?? 0],
    ["Pages read", report.pages ?? 0],
    ["Time taken", `${report.duration_s ?? "–"}s`],
    ["Duplicates removed", (report.notes || []).some((n) => n.includes("duplicate")) ? "yes" : "no"],
  ];
  $("#reportBody").innerHTML = `
    <div class="report-grid">
      ${items.map(([k, v]) => `<div class="report-item"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("")}
    </div>
    ${report.notes?.length ? `<ul class="report-notes">${report.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>` : ""}
  `;
}

/* ---------- cards ---------- */
function renderCards(cards) {
  const container = $("#cardList");
  if (!cards.length) {
    container.innerHTML = `<p class="hint">No cards were made for this deck. Try another page range or a different method.</p>`;
    return;
  }
  container.innerHTML = cards.map(cardHtml).join("");
  bindCardActions(container);
  applyCardFilters();
}

function cardHtml(card) {
  const confidence = Math.round((card.similarity ?? 0) * 100);
  const needsLook = card.status === "unverified";
  return `
    <div class="flash-item ${needsLook ? "unverified" : ""}" data-id="${card.id}" data-page="${card.page_no}">
      <div class="flash-top">
        <span>Page ${card.page_no} · ${esc(card.kind)}</span>
        <span>${needsLook ? '<span class="pill warn">needs a look</span>' : `<span class="pill ok">confirmed</span>`} · <span class="sim">${confidence}%</span></span>
      </div>
      <p class="flash-q" contenteditable="true" data-field="question" spellcheck="false">${esc(card.question)}</p>
      <p class="flash-a" contenteditable="true" data-field="answer" spellcheck="false">${esc(card.answer)}</p>
      ${card.source_text ? `<div class="flash-source">From page ${card.page_no}: ${esc(card.source_text.slice(0, 300))}</div>` : ""}
      <div class="flash-actions">
        <button class="chip" data-action="save">Save edits</button>
        ${needsLook ? `<button class="chip" data-action="accept">Trust this card</button>` : ""}
        <button class="chip danger" data-action="delete">Delete</button>
      </div>
    </div>`;
}

function bindCardActions(container) {
  $$(".chip", container).forEach((btn) =>
    btn.addEventListener("click", () => handleCardAction(btn))
  );
}

async function handleCardAction(btn) {
  const item = btn.closest(".flash-item");
  const id = item.dataset.id;
  const action = btn.dataset.action;
  try {
    if (action === "delete") {
      await api(`/api/cards/${id}`, { method: "DELETE" });
      item.remove();
      toast("Card deleted.");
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
      replaceCard(item, card);
      toast("Edits saved.");
      return;
    }
    if (action === "accept") {
      const card = await api(`/api/cards/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: "accepted" }),
      });
      replaceCard(item, card);
      toast("Card marked as trusted.");
    }
  } catch (err) {
    toast(friendlyError(err.message), "error");
  }
}

function replaceCard(item, card) {
  const wrapper = document.createElement("div");
  wrapper.innerHTML = cardHtml(card);
  const fresh = wrapper.firstElementChild;
  item.replaceWith(fresh);
  bindCardActions($("#cardList"));
}

function applyCardFilters() {
  const page = Number($("#pageFilter").value || 0);
  $$(".flash-item", $("#cardList")).forEach((item) => {
    const show = !page || Number(item.dataset.page) === page;
    item.classList.toggle("hidden", !show);
  });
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
      toast("There are no unconfirmed cards to delete.");
    } else if (data.affected > 0) {
      toast(`Updated ${data.affected} card${data.affected === 1 ? "" : "s"}.`);
    }
  } catch (err) {
    toast(friendlyError(err.message), "error");
  }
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
  const skipped = pages.filter((p) => p.quality !== "good").length;
  const uncovered = pages.filter((p) => p.quality === "good" && p.cards === 0).length;
  const chips = pages
    .map(
      (p) =>
        `<span class="pchip ${p.quality}" title="${esc((p.preview || "").slice(0, 160))}">page ${p.page_no} · ${p.cards} card${p.cards === 1 ? "" : "s"}</span>`
    )
    .join("");
  el.innerHTML = `
    <div class="page-summary-line">
      ${pages.length} pages · ${skipped} had little or no readable text · ${uncovered} readable pages produced no cards
    </div>
    <div class="pchips">${chips}</div>`;
}

function renderPageSummaryFromCards(cards) {
  const counts = {};
  cards.forEach((c) => (counts[c.page_no] = (counts[c.page_no] || 0) + 1));
  const pages = Object.keys(counts)
    .map(Number)
    .sort((a, b) => a - b)
    .map((n) => ({ page_no: n, quality: "good", cards: counts[n], preview: "" }));
  renderPageSummary(pages);
}

/* ---------- decks ---------- */
/**
 * One honest line about whether a deck is ready to trust before an exam.
 * "Needs a look" cards are answers the checker could not confirm; on a deck
 * with none, say so plainly instead of showing an empty state.
 */
function readinessLine(deck) {
  const unverified = deck.unverified_count || 0;
  if (unverified === 0) {
    return `<div class="deck-meta deck-ready ok">✓ every card confirmed</div>`;
  }
  return `<div class="deck-meta deck-ready warn">⚠ ${unverified} card${unverified === 1 ? "" : "s"} need a look before you trust this deck</div>`;
}

async function loadDecks() {
  const container = $("#deckList");
  container.innerHTML = `<p class="hint">Loading…</p>`;
  try {
    const decks = await api("/api/decks");
    if (!decks.length) {
      container.innerHTML = `<div class="card-panel"><p class="hint" style="margin:0">No decks yet. Go to <strong>Create</strong> to turn your first lecture into flashcards.</p></div>`;
      return;
    }
    container.innerHTML = decks
      .map(
        (d) => `
      <div class="deck" data-id="${d.id}">
        <h3>${esc(d.name)}</h3>
        <div class="deck-meta">${esc(d.source_name)}</div>
        <div class="deck-meta">${d.card_count} cards · ${d.page_count} pages</div>
        ${readinessLine(d)}
        <div class="deck-due ${d.stats.due ? "" : "zero"}">${d.stats.due ? `${d.stats.due} due now` : "nothing due"}</div>
        <div class="deck-actions">
          <button class="chip" data-act="study">Study</button>
          <button class="chip" data-act="open">Open cards</button>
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
    container.innerHTML = `<p class="status error">${esc(friendlyError(err.message))}</p>`;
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
    const name = prompt("New name for this deck:");
    if (!name) return;
    await api(`/api/decks/${deckId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    loadDecks();
    toast("Deck renamed.");
    return;
  }
  if (action === "delete") {
    if (!confirm("Delete this deck and all its cards? This cannot be undone.")) return;
    await api(`/api/decks/${deckId}`, { method: "DELETE" });
    loadDecks();
    toast("Deck deleted.");
  }
}

/* ---------- study ---------- */
async function loadStudyDeckOptions(selectId = null) {
  const select = $("#studyDeck");
  try {
    const decks = await api("/api/decks");
    if (!decks.length) {
      select.innerHTML = `<option value="">No decks yet</option>`;
      return;
    }
    // Decks with no cards cannot be studied. Listing them here made the default
    // selection an empty deck, so "nothing is due" looked like a bug. Show them
    // as disabled (so they stay findable) and prefer the first deck with cards.
    const usable = decks.filter((d) => d.card_count > 0);
    select.innerHTML = decks
      .map((d) => {
        const due = d.stats.due;
        const label =
          d.card_count === 0
            ? `${esc(d.name)} — no cards yet`
            : `${esc(d.name)} — ${due} due · ${d.card_count} cards`;
        return `<option value="${d.id}"${d.card_count === 0 ? " disabled" : ""}>${label}</option>`;
      })
      .join("");
    if (selectId && decks.some((d) => d.id === selectId)) select.value = selectId;
    else if (usable.length) select.value = usable[0].id;
    else select.innerHTML = `<option value="">No decks with cards yet — make some on the Create tab</option>`;
  } catch (err) {
    setStatus($("#studyStatus"), friendlyError(err.message), "error");
  }
}

function initStudy() {
  $("#startStudy").addEventListener("click", () => startStudy(false));
  // Changing deck mid-session brings the setup panel back so you can start again.
  $("#studyDeck").addEventListener("change", () => {
    $("#studySetup")?.classList.remove("setup-collapsed");
    $("#studySetup")?.classList.remove("setup-collapsed");
    $("#flashcard")?.classList.remove("reading");
    state.cardExpanded = false;
  });
  $("#reviewAll").addEventListener("click", () => startStudy(true));
  $("#flashcard").addEventListener("click", toggleCard);
  $("#fcSourceMore").addEventListener("click", (e) => {
    e.stopPropagation();
    // Toggling only changes the card's height; the face you are on stays put.
    state.cardExpanded = !state.cardExpanded;
    const card = $("#flashcard");
    if (state.cardExpanded) {
      // Tall enough to fill the window without pushing the card, or the grade
      // buttons under it, off-screen.
      const top = card.getBoundingClientRect().top;
      const grade = $("#gradeRow");
      const gradeSpace = grade && !grade.classList.contains("hidden")
        ? grade.getBoundingClientRect().height + 16
        : 16;
      card.style.setProperty("--reading-top", `${Math.max(120, top)}px`);
      card.style.setProperty("--grade-space", `${gradeSpace}px`);
    }
    card.classList.toggle("reading", state.cardExpanded);
    layoutSource();
  });
  $("#flipBack").addEventListener("click", (e) => {
    e.stopPropagation();
    revealCard(false);
  });
  $("#flashcard").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      toggleCard();
    }
  });
  $$("#gradeRow .grade").forEach((btn) =>
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      gradeCard(btn.dataset.grade);
    })
  );
  $("#prevCard").addEventListener("click", goPrev);
  $("#nextCard").addEventListener("click", goNext);
  document.addEventListener("keydown", (e) => {
    if (!state.current) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      if (e.key === "ArrowLeft") goPrev();
      else goNext();
      return;
    }
    // Space flips the card either way, so you can look at the question again.
    if (e.key === " " && !e.target.closest("input, textarea, select")) {
      e.preventDefault();
      toggleCard();
      return;
    }
    if (!state.revealed) return;
    const active = document.activeElement;
    if (active && (active.tagName === "INPUT" || active.isContentEditable)) return;
    const map = { 1: "again", 2: "hard", 3: "good", 4: "easy" };
    if (map[e.key]) gradeCard(map[e.key]);
  });
}

async function startStudy(reviewAll = false) {
  const deckId = $("#studyDeck").value;
  if (!deckId) {
    setStatus($("#studyStatus"), "There are no decks to study yet.", "error");
    return;
  }
  if (reviewAll) {
    const ok = confirm(
      "Review the whole deck again?\n\n" +
        "This ignores the daily limit on new cards and shows every card, " +
        "including ones that are not due yet. Grading still updates each card’s schedule."
    );
    if (!ok) return;
  }
  try {
    const data = await api(`/api/decks/${deckId}/study${reviewAll ? "?all_cards=true" : ""}`);
    state.queue = data.cards.slice();
    state.session = data.cards.slice();
    state.index = 0;
    state.deckId = deckId;
    state.sessionTotal = data.cards.length;
    state.uncapped = !!data.uncapped;
    $("#studyArea").classList.remove("hidden");
    // Studying is the main event: tuck the setup panel away so the card isn't
    // pushed half a screen down. It comes back when you change decks.
    $("#studySetup")?.classList.add("setup-collapsed");
    if (!state.queue.length) {
      const picked = $("#studyDeck").selectedOptions[0]?.textContent || "this deck";
      const deckName = picked.split(" — ")[0];
      const cardCount = data.stats?.cards ?? 0;
      let msg;
      if (cardCount === 0) {
        msg = `“${deckName}” has no cards yet, so there is nothing to study. Make cards on the Create tab first.`;
      } else if (reviewAll) {
        msg = `“${deckName}” has ${cardCount} cards, but none are accepted yet. Trust some cards on the deck page, then try again.`;
      } else {
        msg =
          `Nothing in “${deckName}” is due right now (${cardCount} cards are scheduled for later). ` +
          "Use “Review whole deck again” for an extra pass, or come back later — spacing out practice is the point!";
      }
      setStatus($("#studyStatus"), msg, cardCount === 0 ? "error" : "ok");
      $("#flashcard").classList.add("hidden");
      $("#gradeRow").classList.add("hidden");
      $("#revealPrompt").classList.add("hidden");
      return;
    }
    setStatus(
      $("#studyStatus"),
      reviewAll
        ? "Reviewing the whole deck — this session ignores the daily new-card limit."
        : "",
      reviewAll ? "ok" : ""
    );
    $("#flashcard").classList.remove("hidden");
    $("#revealPrompt").classList.remove("hidden");
    showIndex(0);
  } catch (err) {
    setStatus($("#studyStatus"), friendlyError(err.message), "error");
  }
}

function updateProgress() {
  const total = state.sessionTotal;
  const graded = state.session.filter((c) => c.graded).length;
  const pct = total ? (graded / total) * 100 : 0;
  $("#studyProgress").textContent =
    total > 0 && state.index < total
      ? `Card ${state.index + 1} of ${total}`
      : total > 0
        ? "All done"
        : "";
  $("#studyBar").style.width = `${pct}%`;
  updateNav();
}

/** Enable/disable Prev and Next and show where the learner is. */
function updateNav() {
  if (!state.current) return;
  $("#prevCard").disabled = state.index <= 0;
  $("#nextCard").disabled = state.index >= state.sessionTotal - 1;
  $("#studyPosition").textContent =
    state.sessionTotal > 0 ? `${state.index + 1} / ${state.sessionTotal}` : "";
}

function renderCard() {
  state.revealed = false;
  state.cardExpanded = false;
  $("#flashcard").classList.remove("flipped", "reading");
  $("#flipBack").classList.add("hidden");
  $("#gradeRow").classList.add("hidden");
  $("#revealPrompt").classList.remove("hidden");
  $("#revealPrompt").textContent = "Click the card, or press Space, to see the answer";
  updateProgress();

  if (!state.current) {
    $("#fcQuestion").textContent = "Session complete 🎉";
    $("#fcAnswer").textContent = "You reviewed every card that was due. Well done.";
    $("#fcKind").textContent = "finished";
    $("#fcSourceText").textContent = "";
    $("#fcSourceMore").hidden = true;
    $("#revealPrompt").classList.add("hidden");
    $("#nextCard").disabled = true;
    $("#prevCard").disabled = state.sessionTotal === 0;
    return;
  }

  const card = state.current;
  $("#fcKind").textContent = card.kind;
  $("#fcQuestion").textContent = card.question;
  $("#fcAnswer").textContent = card.answer;
  const source = card.source_text ? `From page ${card.page_no}\n${card.source_text}` : `From page ${card.page_no}`;
  $("#fcSourceText").textContent = source;
  // Long answers scroll inside the card instead of overflowing it.
  fitScroll($("#fcAnswer"), 3.2);
  layoutSource();
}

/** Size the page-excerpt pane and offer a bigger view when it overflows. */
function layoutSource() {
  const pane = $("#fcSource");
  const more = $("#fcSourceMore");
  if (!pane || !more) return;
  pane.scrollTop = 0;
  // Leave no half-line at the bottom: the panel grows or shrinks to whole lines.
  const line = parseFloat(getComputedStyle(pane).lineHeight) || 17;
  const fit = Math.floor(pane.clientHeight / line) * line;
  if (fit > 0) pane.style.height = state.cardExpanded ? "" : `${fit}px`;
  const overflowing = pane.scrollHeight > pane.clientHeight + 4;
  more.hidden = !overflowing;
  pane.classList.toggle("scrollable", overflowing);
  more.textContent = state.cardExpanded ? "Back to the card" : "Show more of this page";
}

/** Show the card at `index`, or the finished state past the end. */
function showIndex(index) {
  state.index = Math.max(0, Math.min(index, state.sessionTotal));
  state.current = state.session.length > state.index ? state.session[state.index] : null;
  renderCard();
  updateStudyStats();
}

function updateStudyStats() {
  const remaining = state.session.filter((c) => !c.graded).length;
  const newCards = state.session.filter((c) => !c.graded && !c.repetitions).length;
  const parts = [`${remaining} left in this session`];
  if (newCards) parts.push(`${newCards} new`);
  if (state.uncapped) parts.push("whole deck, limit off");
  $("#studyStats").textContent = parts.join(" · ");
}

function goPrev() {
  if (state.index <= 0) return;
  showIndex(state.index - 1);
}

function goNext() {
  if (state.index >= state.sessionTotal - 1 && !state.current) return;
  // Stepping past the last card ends the session.
  showIndex(state.index + 1);
}

function revealCard(show = true) {
  if (!state.current) return;
  state.revealed = show;
  $("#flashcard").classList.toggle("flipped", show);
  $("#gradeRow").classList.toggle("hidden", !show);
  $("#revealPrompt").classList.toggle("hidden", show);
  // Once the answer is graded this card is gone, so flipping back is pointless.
  $("#flipBack").classList.toggle("hidden", !show);
  $("#revealPrompt").textContent = "Click the card, or press Space, to see the answer";
}

/** Add a scroll hint to an element only when its content actually overflows. */
function fitScroll(el, maxEm) {
  if (!el) return;
  const limit = maxEm * parseFloat(getComputedStyle(el).fontSize || "16");
  el.style.maxHeight = `${limit}px`;
  el.classList.toggle("scrollable", el.scrollHeight > limit + 2);
}

function toggleCard() {
  if (!state.current) return;
  revealCard(!state.revealed);
}

async function gradeCard(grade) {
  if (!state.current || !state.revealed) return;
  try {
    const data = await api(`/api/cards/${state.current.id}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ grade }),
    });
    const graded = state.current;
    graded.graded = true;
    graded.next_due = data.stats.due;
    const wasLast = state.index >= state.sessionTotal - 1;
    if (wasLast) {
      // Finished: show the completion state but keep the cards reviewable.
      state.current = null;
      state.index = state.sessionTotal;
      renderCard();
    } else {
      showIndex(state.index + 1);
    }
    updateStudyStats();
  } catch (err) {
    toast(friendlyError(err.message), "error");
  }
}

/* ---------- settings ---------- */
async function loadSettings() {
  try {
    const [s, health] = await Promise.all([api("/api/settings"), api("/api/health")]);
    $("#setUrlShow").textContent = s.llm_base_url || "not set";
    $("#setModelShow").textContent = s.llm_model || "not set";
    $("#setKeyShow").textContent = s.llm_api_key_set
      ? "set (never shown)"
      : "not set — rules-only mode works without it";
    $("#sysStatus").innerHTML = `
      <div><span>AI service</span><span><span class="dot ${s.llm_model ? "on" : "off"}"></span>${esc(s.llm_model || "not set")}${s.llm_backend === "local" ? " (on this computer)" : ""}</span></div>
      <div><span>Secret key</span><span><span class="dot ${s.llm_api_key_set ? "on" : "off"}"></span>${s.llm_api_key_set ? "set on this computer" : "missing"}</span></div>
      <div><span>Answer checking</span><span><span class="dot ${health.embeddings_available ? "on" : "off"}"></span>${health.embeddings_available ? "full (AI + word matching)" : "word matching only"}</span></div>
      <div><span>Where your files go</span><span>stored on this computer only</span></div>
    `;
    syncBackendSelect(s);
  } catch (err) {
    setStatus($("#settingsStatus"), friendlyError(err.message), "error");
  }
}

/** Reflect the active backend in the picker, and say what it means. */
function syncBackendSelect(s) {
  const select = $("#setBackend");
  const hint = $("#setBackendHint");
  if (!select || !hint) return;
  select.value = s.llm_backend || "remote";
  const chosen = (s.llm_backends || []).find((b) => b.name === select.value);
  if (select.value === "local") {
    hint.textContent = chosen
      ? `Local model "${chosen.model}". Nothing leaves this computer. Slower and far less accurate than the remote model, so expect weaker cards.`
      : "Local model. Nothing leaves this computer.";
  } else {
    hint.textContent = chosen
      ? `Remote model "${chosen.model}". Page text is sent to the service; the deck never leaves this computer.`
      : "Remote model.";
  }
}

function initSettings() {
  // The AI address, model and key are read from the environment and are not
  // editable from the browser. Only the choice between the two pre-configured
  // connections can change, and it is sent as a name.
  const select = $("#setBackend");
  if (!select) return;
  select.addEventListener("change", async () => {
    const name = select.value;
    try {
      const next = await api("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ llm_backend: name }),
      });
      syncBackendSelect(next);
      // Re-read both panels so the service/model rows are not stale after a
      // switch. The hint alone changing made the page contradict itself.
      await loadSettings();
      setStatus(
        $("#settingsStatus"),
        name === "local" ? "Now using the local model." : "Now using the remote model.",
        "ok"
      );
      toast(name === "local" ? "Local model selected" : "Remote model selected");
    } catch (err) {
      setStatus($("#settingsStatus"), friendlyError(err.message), "error");
      toast(friendlyError(err.message), "error");
    }
  });
}

/* ---------- boot ---------- */
initTabs();
initGenerate();
loadUnfinished();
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
    toast(`Imported ${data.imported} card${data.imported === 1 ? "" : "s"}.`);
  } catch (err) {
    toast(friendlyError(err.message), "error");
  } finally {
    e.target.value = "";
  }
});
