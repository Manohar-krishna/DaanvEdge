import { createPlayerChat } from "./chat.js";

const featured = ["V Kohli", "JJ Bumrah", "RG Sharma", "MS Dhoni", "RA Jadeja", "Shubman Gill", "Rashid Khan"];
const phases = { powerplay: "Powerplay", middle: "Middle overs", death: "Death overs" };
const number = new Intl.NumberFormat("en-IN");
const decimal = new Intl.NumberFormat("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const date = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
const selector = (id) => document.getElementById(id);
const playerSearch = selector("player-search");
const playerList = selector("player-list");
const loadMessage = selector("load-message");
const retry = selector("retry-load");
const profile = selector("player-content");
const chatLog = selector("chat-log");
const composer = selector("composer");
const question = selector("question");
const send = composer.querySelector("button");
const dialog = selector("data-dialog");
const suggestions = selector("suggestions");

let chat;
let activePlayer;
let activeSeason = null;
let mode = "batting";
let conversation = {};
let performance;

function node(tag, className, content) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (content != null) item.textContent = content;
  return item;
}

function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  const use = document.createElementNS(ns, "use");
  svg.classList.add("icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

function display(value, format = number) {
  return value == null ? "—" : format.format(value);
}

function sourceLink(label, url) {
  const anchor = node("a", "", label);
  anchor.href = url;
  anchor.target = "_blank";
  anchor.rel = "noreferrer";
  return anchor;
}

function action(label, className, callback) {
  const button = node("button", className, label);
  button.type = "button";
  button.addEventListener("click", callback);
  return button;
}

function initials(player) {
  return player.initials || player.name.split(/\s+/).slice(0, 2).map((part) => part[0]).join("").toUpperCase();
}

function renderDirectory() {
  const query = playerSearch.value.trim();
  const preferred = query ? [] : featured.map(chat.getPlayer).filter(Boolean);
  const players = preferred.length ? preferred : chat.searchPlayers(query, 12);
  selector("directory-label").textContent = query ? "Search results" : "Featured players";
  const rows = players.map((player) => {
    const button = action("", "player-row", () => {
      selectPlayer(player);
      syncChatScope();
    });
    button.dataset.playerId = player.id;
    button.setAttribute("aria-pressed", String(player.id === activePlayer?.id));
    const team = player.recent?.[0]?.team;
    const avatar = node("span", "avatar", initials(player));
    avatar.dataset.team = team || "";
    avatar.setAttribute("aria-hidden", "true");
    const label = node("span");
    label.append(node("strong", "", player.name));
    const subtitle = [player.role, team].filter(Boolean).join(" · ");
    if (subtitle) label.append(node("small", "", subtitle));
    button.append(avatar, label, icon("chevron"));
    return button;
  });
  playerList.replaceChildren(...(rows.length ? rows : [node("p", "no-results", "No matching players")]));
}

function selectPlayer(player, { season, discipline } = {}) {
  const playerChanged = player.id !== activePlayer?.id;
  const nextSeason = !playerChanged && season === undefined
    ? activeSeason
    : player.seasons[season] ? String(season) : null;
  const defaultMode = (/bowler/i.test(player.role ?? "") || !player.stats.batting.innings) && player.stats.bowling.innings
    ? "bowling"
    : "batting";
  const nextMode = discipline ?? (playerChanged ? defaultMode : mode);
  const seasonChanged = nextSeason !== activeSeason;
  const modeChanged = nextMode !== mode;
  activePlayer = player;
  activeSeason = nextSeason;
  mode = nextMode;
  if (!playerChanged) {
    if (seasonChanged || modeChanged) updatePerformance({ seasonChanged, modeChanged });
    return;
  }

  selector("crumb-player").textContent = player.name;
  selector("chat-context").textContent = "Discussing " + player.name;
  question.placeholder = "Ask about " + player.name + "…";
  renderProfile();
  for (const button of playerList.querySelectorAll("[data-player-id]")) {
    button.setAttribute("aria-pressed", String(button.dataset.playerId === player.id));
  }
}

function syncChatScope() {
  if (conversation.playerId === activePlayer.id && String(conversation.season ?? "") === (activeSeason ?? "") &&
      conversation.type === mode) return;
  conversation = { playerId: activePlayer.id, season: activeSeason, type: mode, discipline: mode };
}

function buildHero(player) {
  const hero = node("header", "player-hero");
  const copy = node("div", "hero-copy");
  const meta = node("div", "hero-meta");
  const years = Object.keys(player.seasons);
  const latestTeam = player.recent?.[0]?.team;
  const monogram = node("span", "hero-monogram", initials(player));
  monogram.setAttribute("aria-hidden", "true");

  copy.append(node("span", "hero-kicker", player.role || "IPL player"), node("h1", "", player.name));
  for (const detail of [player.country, player.battingStyle ? player.battingStyle + " bat" : null, latestTeam]) {
    if (detail) meta.append(node("span", "", detail));
  }
  const span = years.length > 1 ? years[0] + "–" + years.at(-1) : years[0];
  copy.append(meta, node("p", "hero-period", "Recorded IPL seasons · " + span));

  hero.append(monogram);
  if (player.id === "V Kohli") {
    const art = node("picture", "hero-art");
    const webp = node("source");
    webp.type = "image/webp";
    webp.srcset = "./assets/virat-kohli.webp";
    const photo = node("img");
    photo.alt = "Virat Kohli on a cricket field";
    photo.addEventListener("load", () => {
      hero.classList.add("has-portrait");
      monogram.hidden = true;
    });
    photo.addEventListener("error", () => art.remove());
    art.append(webp, photo);
    photo.src = "./assets/virat-kohli.jpg";
    hero.append(art);
  }
  hero.append(copy);
  return hero;
}

function buildBio(player) {
  const bio = node("section", "bio-card");
  const title = node("div", "bio-head");
  title.append(node("h2", "", "Player bio"));
  if (player.sourceUrl) title.append(sourceLink("Source · " + player.sourceLabel, player.sourceUrl));
  bio.append(title, node("p", "", player.bio || "A sourced biography is pending for " + player.name + "."));
  const details = [
    player.bowlingStyle ? "Bowling style · " + player.bowlingStyle : null,
    player.teams.length ? "Recorded teams · " + player.teams.join(", ") : null,
  ].filter(Boolean);
  if (details.length) bio.append(node("p", "style-line", details.join("   /   ")));
  return bio;
}

function buildMetrics(values, className) {
  const list = node("dl", className);
  for (const [label, value, hint] of values) {
    const metric = node("div", className === "metrics" ? "metric" : "");
    const detail = node("dd", "", value);
    if (hint) detail.append(node("small", "", hint));
    metric.append(node("dt", "", label), detail);
    list.append(metric);
  }
  return list;
}

function buildTable(columns, values, label, className = "") {
  const scroll = node("div", "table-scroll " + className);
  scroll.tabIndex = 0;
  scroll.setAttribute("role", "region");
  scroll.setAttribute("aria-label", label);
  const table = node("table", "stats-table");
  const header = node("thead");
  const headRow = node("tr");
  for (const title of columns) {
    const th = node("th", "", title);
    th.scope = "col";
    headRow.append(th);
  }
  header.append(headRow);
  const body = node("tbody");
  for (const row of values) {
    const tr = node("tr");
    for (const value of row) tr.append(node("td", "", value ?? "—"));
    body.append(tr);
  }
  table.append(header, body);
  scroll.append(table);
  return scroll;
}

function setScope(scope) {
  selectPlayer(activePlayer, scope);
  syncChatScope();
}

function buildStatsControls(player) {
  const section = node("section");
  const head = node("div", "section-head");
  const title = node("div");
  const appearances = node("p");
  title.append(node("h2", "", "IPL performance"), appearances);

  const selectWrap = node("div", "select-wrap");
  const select = node("select");
  select.id = "season";
  select.setAttribute("aria-label", "Filter statistics by season");
  const all = node("option", "", "All seasons");
  all.value = "";
  select.append(all);
  for (const year of Object.keys(player.seasons).reverse()) {
    const option = node("option", "", year);
    option.value = year;
    select.append(option);
  }
  select.addEventListener("change", () => setScope({ season: select.value }));
  selectWrap.append(select, icon("down"));

  head.append(title, selectWrap);
  section.append(head);
  const tabs = node("div", "mode-picker");
  tabs.setAttribute("role", "group");
  tabs.setAttribute("aria-label", "Statistics type");
  const batting = action("Batting", "", () => setScope({ discipline: "batting" }));
  const bowling = action("Bowling", "", () => setScope({ discipline: "bowling" }));
  tabs.append(batting, bowling);
  const metrics = node("div");
  section.append(tabs, metrics);
  return { section, appearances, select, batting, bowling, metrics };
}

function buildStatMetrics(stats) {
  const record = stats[mode];
  const values = mode === "batting" ? [
    ["Runs", record.innings ? display(record.runs) : "—", display(record.innings) + " innings"],
    ["Average", display(record.average, decimal), "Runs per dismissal"],
    ["Strike rate", display(record.strikeRate, decimal), "Runs per 100 balls"],
    ["Highest score", display(record.highest) + (record.highestNotOut ? "*" : ""), display(record.hundreds) + " centuries"],
  ] : [
    ["Wickets", record.innings ? display(record.wickets) : "—", display(record.innings) + " innings"],
    ["Economy", display(record.economy, decimal), "Runs per over"],
    ["Average", display(record.average, decimal), "Runs per wicket"],
    ["Best figures", record.bestWickets == null ? "—" : record.bestWickets + "/" + record.bestRuns, "Wickets / runs"],
  ];
  return buildMetrics(values, "metrics");
}

function buildTrend(player) {
  const metric = mode === "batting" ? "runs" : "wickets";
  const card = node("section", "chart-card");
  card.append(node("h3", "", mode === "batting" ? "Runs by season" : "Wickets by season"));
  const entries = Object.entries(player.seasons).filter(([, stats]) => stats[mode].innings);
  if (!entries.length) {
    card.append(node("p", "", "No recorded " + mode + " innings."));
    return card;
  }
  card.append(node("p", "", "Select a season to see its metrics."));
  const scroll = node("div", "chart-scroll");
  const chart = node("div", "chart");
  const max = Math.max(1, ...entries.map(([, stats]) => stats[mode][metric]));
  for (const [year, stats] of entries) {
    const value = stats[mode][metric];
    const button = action("", "chart-bar", () => setScope({ season: activeSeason === year ? null : year }));
    const label = year + " · " + display(value) + " " + metric;
    button.title = label;
    button.dataset.year = year;
    button.setAttribute("aria-label", label);
    const fill = node("span", "bar-fill");
    fill.style.setProperty("--bar-height", (value / max * 105) + "px");
    button.append(fill, node("span", "", year.slice(2)));
    chart.append(button);
  }
  scroll.append(chart);
  card.append(scroll);
  return card;
}

function buildBreakdown(player) {
  const card = node("section", "chart-card breakdown");
  const splits = activeSeason ? player.seasons[activeSeason].splits : player.splits;
  card.append(node("h3", "", "Innings phase splits"));
  if (!splits) return card;
  const columns = mode === "batting"
    ? ["Phase", "Runs", "Balls", "Strike rate"]
    : ["Phase", "Wickets", "Legal balls", "Economy"];
  const rows = Object.entries(phases).map(([key, label]) => {
    const record = splits[key][mode];
    return mode === "batting"
      ? [label, display(record.runs), display(record.balls), display(record.strikeRate, decimal)]
      : [label, display(record.wickets), display(record.balls), display(record.economy, decimal)];
  });
  card.append(buildTable(columns, rows, "IPL innings phase splits"));
  return card;
}

function buildRecent(player) {
  const card = node("section", "chart-card");
  card.append(node("h3", "", "Recent recorded appearances"));
  const recent = player.recent.filter((match) => !activeSeason || String(match.season) === activeSeason).slice(0, 5);
  if (!recent.length) {
    const message = activeSeason
      ? "Match details for " + activeSeason + " are outside this player’s recent-appearance window."
      : "No recent appearances in the dataset.";
    card.append(node("p", "", message));
    return card;
  }
  if (activeSeason) {
    const total = player.seasons[activeSeason].matches;
    if (recent.length < total) {
      card.append(node("p", "", "Showing " + display(recent.length) + " of " + display(total) + " recorded appearances in " + activeSeason + "."));
    }
  }
  const rows = recent.map((match) => [
    date.format(new Date(match.date)), match.opponent, display(match.runs), display(match.wickets),
  ]);
  card.append(buildTable(["Date", "Opponent", "Runs", "Wickets"], rows, "Recent recorded appearances"));
  return card;
}

function renderProfile() {
  const player = activePlayer;
  performance = {
    ...buildStatsControls(player),
    trend: node("div"),
    breakdown: node("div"),
    recent: node("div"),
  };
  updatePerformance({ seasonChanged: true, modeChanged: true });
  profile.replaceChildren(buildHero(player), buildBio(player), performance.section, performance.trend,
    performance.breakdown, performance.recent);
}

function updatePerformance({ seasonChanged, modeChanged }) {
  const stats = activeSeason ? activePlayer.seasons[activeSeason] : activePlayer.stats;
  const { appearances, select, batting, bowling, metrics, trend, breakdown, recent } = performance;
  appearances.textContent = display(stats.matches) + (stats.matches === 1 ? " recorded appearance" : " recorded appearances");
  select.value = activeSeason ?? "";
  batting.setAttribute("aria-pressed", String(mode === "batting"));
  bowling.setAttribute("aria-pressed", String(mode === "bowling"));
  metrics.replaceChildren(buildStatMetrics(stats));
  if (modeChanged) trend.replaceChildren(buildTrend(activePlayer));
  for (const bar of trend.querySelectorAll("[data-year]")) {
    bar.setAttribute("aria-pressed", String(bar.dataset.year === activeSeason));
  }
  const previousOffset = breakdown.querySelector(".table-scroll")?.scrollLeft ?? 0;
  breakdown.replaceChildren(buildBreakdown(activePlayer));
  const table = breakdown.querySelector(".table-scroll");
  if (previousOffset && table) table.scrollLeft = previousOffset;
  if (seasonChanged) recent.replaceChildren(buildRecent(activePlayer));
}

function addMessage(response, user = false) {
  const message = node("article", "message" + (user ? " user-message" : ""));
  if (user) {
    message.append(node("p", "", response));
    message.setAttribute("aria-label", "Your question");
  } else {
    const mark = node("span", "chat-mark");
    mark.append(icon("bars"));
    const content = node("div", "message-content");
    content.append(node("p", "message-caption", "DaanvEdge"));
    const bubble = node("div", "bubble");
    if (response.title) bubble.append(node("h3", "", response.title));
    bubble.append(node("p", "", response.text));
    if (response.metrics?.length) {
      bubble.append(buildMetrics(response.metrics.map(({ label, value }) => [label, value]), "chat-metrics"));
    }
    if (response.table) {
      bubble.append(buildTable(response.table.columns, response.table.rows, response.title || "Chat statistics", "chat-table"));
    }
    if (response.source) bubble.append(sourceLink(response.source.label, response.source.url));
    content.append(bubble);
    message.append(mark, content);
  }
  chatLog.append(message);
  return message;
}

function renderSuggestions() {
  const prompts = [
    ["Recent form", () => ask("Show recent form")],
    ["Phase splits", () => ask("Show phase splits")],
  ];
  const kohli = chat.getPlayer("V Kohli");
  const sharma = chat.getPlayer("RG Sharma");
  if (kohli && sharma) {
    prompts.push(["Compare players", () => {
      const otherPlayer = activePlayer.id === sharma.id ? kohli : sharma;
      ask("Compare " + activePlayer.name + " and " + otherPlayer.name);
    }]);
  }
  suggestions.replaceChildren(...prompts.map(([label, callback]) => action(label, "", callback)));
}

function ask(prompt, demo = false) {
  const result = chat.answer(prompt, conversation);
  const message = addMessage(prompt, true);
  if (result.playerId && result.type !== "help") {
    const discipline = result.discipline ?? (["batting", "bowling"].includes(result.type) ? result.type : undefined);
    selectPlayer(chat.getPlayer(result.playerId), {
      season: result.type === "bio" ? undefined : result.season,
      discipline,
    });
    conversation = result;
  }
  addMessage(result);
  if (!demo) {
    chatLog.scrollTop += message.getBoundingClientRect().top - chatLog.getBoundingClientRect().top - 12;
    question.focus({ preventScroll: true });
  }
}

function resetChat(showExample = false) {
  chatLog.replaceChildren();
  conversation = {};
  syncChatScope();
  question.value = "";
  send.disabled = true;
  addMessage({
    text: "Ask about " + activePlayer.name + " or any IPL player in the dataset. Try a season, an innings phase, or a player comparison.",
  });
  if (showExample) ask("Show career " + mode + " stats", true);
  chatLog.scrollTop = 0;
}

async function fetchAsset(filename) {
  const response = await fetch("./" + filename);
  if (!response.ok) throw new Error(filename + " returned HTTP " + response.status);
  return response;
}

async function readPlayerData() {
  if (typeof DecompressionStream === "function") {
    try {
      const response = await fetchAsset("player_data.json.gz");
      const stream = response.body.pipeThrough(new DecompressionStream("gzip"));
      return await new Response(stream).json();
    } catch {
      // Allow older checkouts and static hosts without the gzip asset.
    }
  }
  return (await fetchAsset("player_data.json")).json();
}

async function readPlayerBios() {
  try {
    return await (await fetchAsset("player_bios.json")).json();
  } catch (error) {
    console.warn("Player biographies could not load", error);
    return {};
  }
}

async function start() {
  retry.hidden = true;
  loadMessage.textContent = "Loading IPL player records…";
  profile.hidden = true;
  playerSearch.disabled = true;
  question.disabled = true;
  try {
    const [data, bios] = await Promise.all([readPlayerData(), readPlayerBios()]);
    chat = createPlayerChat(data, bios);
    const initialPlayer = featured.map(chat.getPlayer).find(Boolean) ?? chat.searchPlayers("", 1)[0];
    if (!initialPlayer) throw new Error("The player snapshot is empty");
    activePlayer = null;
    selectPlayer(initialPlayer);
    renderDirectory();
    renderSuggestions();
    resetChat(true);
    selector("coverage-label").textContent = "IPL " + data.seasons[0] + "–" + data.seasons.at(-1);
    selector("load-state").hidden = true;
    profile.hidden = false;
    playerSearch.disabled = false;
    question.disabled = false;
  } catch (error) {
    loadMessage.textContent = "IPL records could not load.";
    retry.hidden = false;
    console.error(error);
  }
}

retry.addEventListener("click", start);
playerSearch.addEventListener("input", (event) => {
  if (chat && !event.isComposing) renderDirectory();
});
playerSearch.addEventListener("compositionend", () => { if (chat) renderDirectory(); });
playerSearch.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.isComposing) {
    const firstResult = playerList.querySelector("button");
    firstResult?.click();
    firstResult?.focus();
  }
});
document.addEventListener("keydown", (event) => {
  const target = event.target;
  const editing = target instanceof HTMLElement && (target.isContentEditable || target.matches("input, textarea, select"));
  if (event.key === "/" && !event.metaKey && !event.ctrlKey && !event.altKey && !event.isComposing &&
      !event.defaultPrevented && !dialog.open && !playerSearch.disabled && !editing) {
    event.preventDefault();
    playerSearch.focus();
  }
});
selector("new-chat").addEventListener("click", () => {
  if (!activePlayer) return;
  resetChat();
  question.focus({ preventScroll: true });
});
question.addEventListener("input", () => { send.disabled = !question.value.trim(); });
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!send.disabled) composer.requestSubmit();
  }
});
composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const prompt = question.value.trim();
  if (!prompt || !chat) return;
  question.value = "";
  send.disabled = true;
  ask(prompt);
});
for (const id of ["coverage-button", "definitions-button"]) {
  selector(id).addEventListener("click", () => dialog.showModal());
}
start();
