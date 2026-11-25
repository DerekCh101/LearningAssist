// Headless UI smoke test: loads the real index.html + app.js in jsdom with a
// mocked fetch and checks that tabs, card rendering and study flip work.
// Run with: node tests/ui/smoke.mjs
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { JSDOM } from "jsdom";

const here = dirname(fileURLToPath(import.meta.url));
const web = join(here, "..", "..", "app", "web");

const html = readFileSync(join(web, "index.html"), "utf8");
const appJs = readFileSync(join(web, "app.js"), "utf8");

const DECKS = [
  {
    id: "d1",
    name: "Demo deck",
    source_name: "slides.pdf",
    approach: "approach1",
    card_count: 2,
    unverified_count: 0,
    page_count: 2,
    stats: { cards: 2, reviewed: 0, due: 2, leeches: 0 },
  },
];

const EMPTY_DECK = {
  id: "d0",
  name: "Unfinished deck",
  source_name: "slides.pdf",
  source_ext: ".pdf",
  approach: "approach3",
  card_count: 0,
  unverified_count: 0,
  page_count: 94,
  stats: { cards: 0, reviewed: 0, due: 0, leeches: 0 },
};

const LONG_TEXT = "Energy is minimised. ".repeat(120);
const UNFINISHED_DECK = {
  deck: { id: "d0", name: "Unfinished deck", approach: "approach3", meta: { cards_per_page: 2 } },
  pages: [
    {
      page_no: 1,
      quality: "good",
      chars: LONG_TEXT.length,
      text: LONG_TEXT,
      preview: LONG_TEXT.slice(0, 280),
    },
    {
      page_no: 2,
      quality: "good",
      chars: 95,
      text: "Outline\nIntroduction\nSecurity\nPrivacy",
      preview: "Outline\nIntroduction\nSecurity\nPrivacy",
    },
  ],
  cards: [],
  stats: { cards: 0, reviewed: 0, due: 0, leeches: 0 },
};

const CARDS = [
  {
    id: "c1",
    deck_id: "d1",
    page_no: 1,
    question: "What is a classifier?",
    answer: "A model that assigns labels.",
    kind: "definition",
    status: "accepted",
    source_text: "A classifier assigns inputs to discrete labels.",
    similarity: 0.9,
    meta: {},
  },
  {
    id: "c2",
    deck_id: "d1",
    page_no: 2,
    question: "What is regression?",
    answer: "A model that predicts a number.",
    kind: "definition",
    status: "accepted",
    source_text: "Regression predicts a continuous number.",
    similarity: 0.88,
    meta: {},
  },
];

function respond(path) {
  if (path === "/api/decks") return [EMPTY_DECK, ...DECKS];
  if (path === "/api/decks/d0") return UNFINISHED_DECK;
  if (path === "/api/health")
    return { status: "ok", llm_configured: true, llm_model: "m", embeddings_available: false };
  if (path === "/api/settings")
    return {
      llm_base_url: "u",
      llm_model: "m",
      llm_api_key_set: false,
      llm_api_key_hint: "",
      cards_per_page: 3,
      tfidf_min_similarity: 0.18,
      embed_min_similarity: 0.45,
      enable_embeddings: true,
      embeddings_available: false,
      enable_ocr: false,
    };
  if (path === "/api/decks/d1") return { deck: DECKS[0], pages: [], cards: CARDS, stats: DECKS[0].stats };
  if (path === "/api/decks/d1/study") return { cards: CARDS, stats: DECKS[0].stats, uncapped: false };
  if (path === "/api/decks/d1/study?all_cards=true")
    return { cards: CARDS, stats: DECKS[0].stats, uncapped: true };
  if (path.endsWith("/review"))
    return { state: { repetitions: 1 }, stats: { cards: 2, reviewed: 1, due: 1, leeches: 0 } };
  return {};
}

const dom = new JSDOM(html, { runScripts: "outside-only", url: "http://localhost/" });
const { window } = dom;

window.fetch = async (path, opts = {}) => {
  const body = respond(String(path).replace("http://localhost", ""));
  return {
    ok: true,
    status: 200,
    statusText: "OK",
    headers: { get: () => null },
    async json() {
      return body;
    },
    async text() {
      return JSON.stringify(body);
    },
  };
};
window.alert = () => {};
window.confirm = () => true;

let failures = 0;
function check(name, cond) {
  if (cond) {
    console.log(`ok   ${name}`);
  } else {
    failures += 1;
    console.error(`FAIL ${name}`);
  }
}

const tick = () => new Promise((r) => setTimeout(r, 0));

window.eval(appJs);

// Tabs
const decksTab = window.document.querySelector('[data-tab="decks"]');
decksTab.click();
await tick();
await tick();
check("decks tab activates", decksTab.classList.contains("active"));
check(
  "deck view visible",
  window.document.getElementById("view-decks").classList.contains("active")
);
check(
  "deck rendered",
  window.document.getElementById("deckList").textContent.includes("Demo deck")
);

// Study flow
const studyTab = window.document.querySelector('[data-tab="study"]');
studyTab.click();
await tick();
await tick();
const deckSelect = window.document.getElementById("studyDeck");
check(
  "empty deck is not preselected",
  deckSelect.value === DECKS[0].id,
  `selected ${deckSelect.value}`
);
const emptyOption = [...deckSelect.options].find((o) => o.value === EMPTY_DECK.id);
check("empty deck is listed but disabled", !!emptyOption && emptyOption.disabled);
check(
  "deck options say how many cards",
  deckSelect.options[1].textContent.includes("cards"),
  deckSelect.options[1].textContent
);
window.document.getElementById("startStudy").click();
await tick();
await tick();
const fc = window.document.getElementById("flashcard");
check("study area shown", !window.document.getElementById("studyArea").classList.contains("hidden"));
check(
  "review-whole-deck control present",
  !!window.document.getElementById("reviewAll")
);
check("question shown", window.document.getElementById("fcQuestion").textContent.includes("classifier"));
check("answer hidden before reveal", !fc.classList.contains("flipped"));
fc.click();
check("answer revealed on click", fc.classList.contains("flipped"));
// The quoted page text must be the full text, not a clipped slice.
check(
  "full page text is quoted on the card",
  window.document.getElementById("fcSourceText").textContent.includes(
    "A classifier assigns inputs to discrete labels."
  )
);
check(
  "setup panel collapses while studying",
  window.document.getElementById("studySetup").classList.contains("setup-collapsed")
);
check("card starts in normal height", !fc.classList.contains("reading"));
window.document.getElementById("fcSourceMore").click();
check("show-more grows the card", fc.classList.contains("reading"));
check("still on the answer side after growing", fc.classList.contains("flipped"));
window.document.getElementById("fcSourceMore").click();
check(
  "show-more toggles back and keeps the face",
  !fc.classList.contains("reading") && fc.classList.contains("flipped")
);
check(
  "back-to-question button offered",
  !window.document.getElementById("flipBack").classList.contains("hidden")
);
window.document.getElementById("flipBack").click();
check("can flip back to the question", !fc.classList.contains("flipped"));
check(
  "grade buttons hidden while flipped back",
  window.document.getElementById("gradeRow").classList.contains("hidden")
);
fc.click();
check("can flip forward again", fc.classList.contains("flipped"));check(
  "grade buttons shown",
  !window.document.getElementById("gradeRow").classList.contains("hidden")
);
const prevBtn = window.document.getElementById("prevCard");
const nextBtn = window.document.getElementById("nextCard");
check("prev disabled on the first card", prevBtn.disabled);
check("next enabled with two cards", !nextBtn.disabled);
check(
  "position indicator shown",
  window.document.getElementById("studyPosition").textContent.trim() === "1 / 2",
  window.document.getElementById("studyPosition").textContent
);

nextBtn.click();
check(
  "next moves to the second card",
  window.document.getElementById("studyPosition").textContent.trim() === "2 / 2"
);
check("prev becomes enabled", !prevBtn.disabled);
check("next disabled on the last card", nextBtn.disabled);
check("answer hidden again after navigation", !fc.classList.contains("flipped"));

prevBtn.click();
check(
  "prev returns to the first card",
  window.document.getElementById("studyPosition").textContent.trim() === "1 / 2"
);

// Grade both cards: the session should finish on the second grade.
fc.click();
window.document.querySelector('[data-grade="good"]').click();
await tick();
await tick();
check(
  "grading advances to the next card",
  window.document.getElementById("studyPosition").textContent.trim() === "2 / 2"
);
fc.click();
window.document.querySelector('[data-grade="good"]').click();
await tick();
await tick();
check(
  "session ends after the last card",
  window.document.getElementById("fcQuestion").textContent.includes("complete")
);
prevBtn.click();
check(
  "can still look back after finishing",
  window.document.getElementById("studyPosition").textContent.trim() === "2 / 2"
);

// ---- Pass 1: unfinished decks, no-cards warning, page expansion ----
check("unfinished deck listed with Continue", !!window.document.querySelector(".continue-deck"));
const continueBtn = window.document.querySelector('.continue-deck[data-deck="d0"]');
check(
  "Continue targets the zero-card deck",
  !!continueBtn && continueBtn.dataset.deck === "d0"
);

continueBtn.click();
await tick();
await tick();

check(
  "Continue loads the saved pages",
  !window.document.getElementById("extractResult").classList.contains("hidden") &&
    window.document.querySelectorAll("#pageList .page-item").length === 2
);
check(
  "Continue restores the saved cards-per-page",
  window.document.getElementById("cardsPerPage").value === "2"
);
check(
  "warning says pages saved but no cards",
  window.document.getElementById("noCardsTitle").textContent.includes("no cards yet")
);
check(
  "only the long page gets a toggle",
  window.document.querySelectorAll("#pageList .page-toggle").length === 1
);
check(
  "the short page is shown in full, untruncated",
  window.document
    .querySelector('#pageList .page-item[data-page="2"]')
    .classList.contains("brief")
);
const toggle = window.document.querySelector("#pageList .page-toggle");
check("full-text toggle is rendered for long pages", !!toggle);
const item = toggle.closest(".page-item");
check(
  "toggle sits below the excerpt, not above it",
  item.lastElementChild === toggle &&
    item.querySelector(".page-preview").compareDocumentPosition(toggle) ===
      window.Node.DOCUMENT_POSITION_FOLLOWING
);
check("page starts collapsed", item.classList.contains("collapsed"));
toggle.click();
check("toggle expands the page", item.classList.contains("expanded"));
check("toggle label flips to Hide text", toggle.textContent.includes("Hide text"));
check("full text is in the DOM in full", item.querySelector(".page-preview").textContent.length === LONG_TEXT.length);
toggle.click();
check("toggle collapses again", item.classList.contains("collapsed"));

if (failures) {
  console.error(`\n${failures} UI check(s) failed`);
  process.exit(1);
}
console.log("\nall UI checks passed");
