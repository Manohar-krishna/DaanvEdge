const PHASES = {
  powerplay: "Powerplay",
  middle: "Middle overs",
  death: "Death overs",
};
const COMPARE = /\b(compare|compares|compared|comparison|head to head|versus|vs|v)\b/;
const BOWLING = /\b(bowl(?:ed|er|ing|s)?|wickets?|economy|overs bowled|runs conceded|dot balls?|best figures)\b/;
const BATTING = /\b(batting|batter|runs|bat|strike rate|average|centuries|fifties|boundaries|fours|sixes|50s|100s|(?:high|highest|top|best) scores?)\b/;
const CONTEXTUAL_VIEWS = ["batting", "bowling", "recent", "phase", "compare"];

const numberFormat = new Intl.NumberFormat("en-IN");
const rateFormat = new Intl.NumberFormat("en-IN", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
const dateFormat = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
  year: "numeric",
  timeZone: "UTC",
});

function normalize(value) {
  return String(value ?? "")
    .normalize("NFKD")
    .replace(/\b(what|who|where|how)['’]s\b/giu, "$1 is")
    .replace(/['’]s\b/giu, "")
    .replace(/\p{Mark}|['’]/gu, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

function number(value) {
  return value == null ? "—" : numberFormat.format(value);
}

function rate(value) {
  return value == null ? "—" : rateFormat.format(value);
}

function battingBest(batting) {
  return batting.highest == null ? "—" : `${batting.highest}${batting.highestNotOut ? "*" : ""}`;
}

function bowlingBest(bowling) {
  return bowling.bestWickets == null ? "—" : `${bowling.bestWickets}/${bowling.bestRuns}`;
}

function metric(label, value) {
  return { label, value };
}

function table(columns, rows) {
  return { columns, rows };
}

function aliasesFor(player) {
  const names = [player.id, player.name, ...(player.aliases ?? [])];
  for (const name of [player.id, player.name]) {
    const words = normalize(name).split(" ");
    if (words.at(-1)?.length >= 3) names.push(words.at(-1));
  }
  const firstName = normalize(player.name).split(" ")[0];
  if (player.name !== player.id && firstName.length >= 4) names.push(firstName);
  if (player.initials?.length >= 3) names.push(player.initials);
  return [...new Set(names.map(normalize).filter(Boolean))];
}

function inferType(question) {
  if (/\b(predict|predictions?|forecasts?|auction|daanv score|value delta|form index|trajectory band|bet confidence)\b/.test(question)) {
    return "unavailable";
  }
  if (COMPARE.test(question)) return "compare";
  if (/\b(bio|biography|background|birth|birthday|batting style|bowling style|country|nationality|where is|where was|teams?|franchises?|profile|who is|tell me about)\b/.test(question)) return "bio";
  if (/\b(powerplay|death|middle|phases?|splits?)\b/.test(question)) return "phase";
  if (/\b(season by season|year by year|all seasons|seasons|season breakdown|breakdown by season)\b/.test(question)) return "seasons";
  if (/\b(recent|form|latest|last|past|lately)\b/.test(question)) return "recent";
  if (BOWLING.test(question)) return "bowling";
  if (BATTING.test(question)) return "batting";
  if (/\b(stats|statistics|metrics|career|summary|overview|record|matches|season|performance)\b/.test(question)) return "summary";
  return null;
}

function isMissingSubject(question) {
  const explicit = question.match(/\b(?:who is|tell me about|(?:bio(?:graphy)?|profile|stats|statistics|metrics|runs|wickets) (?:for|of)) (.+)$/)?.[1];
  if (explicit) {
    const [subject, secondWord] = explicit.split(" ");
    if (subject === "namedplayer" && (!secondWord || isSubjectQualifier(secondWord))) return false;
    return !/^(?:his|her|him|them|their|our|this|the|all|last|latest|recent|every|next|\d+)(?: |$)/.test(explicit);
  }
  const subject = question
    .replace(/^(?:please )?(?:(?:show|give|list|display)(?: me)?|what about|how about) /, "")
    .match(/^([a-z0-9 ]+?) (?:ipl )?career (?:stats|statistics|metrics|batting|bowling)\b/)?.[1];
  return Boolean(subject && !/\bnamedplayer\b/.test(subject)
    && !/^(?:tell|what|how|can|could|i|his|her|their|the|my)\b/.test(subject));
}

function isSubjectQualifier(word) {
  return /^(?:in|for|of|has|did|does|is|are|had|scores?|career|overall|stats|statistics|metrics|performance|during|across|from|on|over|at|with|to|if|and|against|versus|vs|v|batting|bowling|seasons?|runs|wickets|economy|strike|compares?|who|please|\d+)$/.test(word);
}

function comparisonHasExtraNameWord(question) {
  const afterAlias = question.match(/\b(?:versus|vs|v|and|with|against|to) namedplayer (\S+)/)?.[1];
  return afterAlias && !isSubjectQualifier(afterAlias);
}

function seasonFor(question, player, coveredSeasons) {
  const years = [...new Set(question.match(/\b20\d{2}\b/g) ?? [])];
  const relative = question.match(/\b(this|last|latest|most recent) season\b/)?.[1];
  if (years.length) return { year: Number(years[0]), multiple: years.length > 1, relative };
  if (!relative) return { year: null };
  const year = relative === "this" || relative === "last"
    ? new Date().getFullYear() - Number(relative === "last")
    : Number(Object.keys(player?.seasons ?? {}).at(-1) ?? coveredSeasons.at(-1)) || null;
  return { year, relative };
}

function suggestionsFor(player) {
  if (!player) return ["Virat Kohli career stats", "Jasprit Bumrah bowling stats", "Compare Rohit Sharma and Virat Kohli"];
  return ["Show recent form", "Show phase splits", "Show season breakdown"];
}

function buildSummary(player, stats, label) {
  const { batting, bowling, matches } = stats;
  const { name } = player;
  return {
    title: `${name} · ${label}`,
    text: `${name} has ${number(matches)} recorded IPL ${matches === 1 ? "appearance" : "appearances"} in this view. The batting and bowling figures below come from the recorded deliveries.`,
    metrics: [
      metric("Runs", batting.innings ? number(batting.runs) : "—"),
      metric("Strike rate", rate(batting.strikeRate)),
      metric("Wickets", bowling.innings ? number(bowling.wickets) : "—"),
      metric("Economy", rate(bowling.economy)),
    ],
  };
}

function buildBatting(player, { batting }, label) {
  const title = `${label} batting · ${player.name}`;
  if (!batting.innings) return { title, text: `${player.name} has no recorded batting innings in this view.` };
  return {
    title,
    text: `${player.name} scored ${number(batting.runs)} runs across ${number(batting.innings)} recorded IPL batting innings in this view.`,
    metrics: [
      metric("Runs", number(batting.runs)),
      metric("Average", rate(batting.average)),
      metric("Strike rate", rate(batting.strikeRate)),
      metric("Highest score", battingBest(batting)),
    ],
    table: table(["Balls faced", "Fours", "Sixes", "50s", "100s", "Not outs"], [[
      number(batting.balls), number(batting.fours), number(batting.sixes),
      number(batting.fifties), number(batting.hundreds), number(batting.notOuts),
    ]]),
  };
}

function buildBowling(player, { bowling }, label) {
  const title = `${label} bowling · ${player.name}`;
  if (!bowling.innings) return { title, text: `${player.name} has no recorded bowling innings in this view.` };
  return {
    title,
    text: `${player.name} took ${number(bowling.wickets)} ${bowling.wickets === 1 ? "wicket" : "wickets"} in ${number(bowling.innings)} recorded IPL bowling innings in this view.`,
    metrics: [
      metric("Wickets", number(bowling.wickets)),
      metric("Economy", rate(bowling.economy)),
      metric("Average", rate(bowling.average)),
      metric("Best figures", bowlingBest(bowling)),
    ],
    table: table(["Overs", "Legal balls", "Runs conceded", "Dot balls", "Bowling strike rate"], [[
      `${Math.floor(bowling.balls / 6)}.${bowling.balls % 6}`,
      number(bowling.balls), number(bowling.runs), number(bowling.dotBalls), rate(bowling.strikeRate),
    ]]),
  };
}

function buildBio(player) {
  const teams = player.teams?.length ? `Recorded IPL team codes include ${player.teams.join(", ")}.` : "";
  const introduction = player.bio ?? `The dataset lists this player as ${player.id}. A verified biography is still to be added.`;
  const metrics = [
    metric("Role", player.role),
    metric("Country", player.country),
    metric("Batting style", player.battingStyle),
    metric("Bowling style", player.bowlingStyle),
  ].filter(({ value }) => value);
  const source = player.sourceUrl ? { url: player.sourceUrl, label: player.sourceLabel || "Player profile" } : undefined;
  return {
    title: player.name,
    text: [introduction, teams].filter(Boolean).join(" "),
    metrics,
    source,
  };
}

function buildSeasons(player) {
  const seasons = Object.entries(player.seasons ?? {}).reverse();
  return {
    title: `IPL career by season · ${player.name}`,
    text: `${player.name} has recorded IPL appearances across ${seasons.length} ${seasons.length === 1 ? "season" : "seasons"} in the dataset.`,
    table: table(["Season", "Matches", "Runs", "Strike rate", "Wickets", "Economy"], seasons.map(([year, stats]) => [
      year, number(stats.matches), stats.batting.innings ? number(stats.batting.runs) : "—", rate(stats.batting.strikeRate),
      stats.bowling.innings ? number(stats.bowling.wickets) : "—", rate(stats.bowling.economy),
    ])),
  };
}

function buildPhases(player, question, season, context) {
  const title = `${season ?? "Career"} phase splits · ${player.name}`;
  const splits = season ? player.seasons?.[season]?.splits : player.splits;
  const selected = question.match(/\b(powerplay|middle|death)\b/g) ?? [];
  const followup = context.type === "phase" && !/\b(phases?|splits?)\b/.test(question);
  const phaseKeys = selected.length ? selected : (followup && context.phaseKeys) || Object.keys(PHASES);
  const bowling = BOWLING.test(question)
    || (!BATTING.test(question)
      && (followup ? context.discipline === "bowling" : /\bbowler\b/i.test(player.role) || !player.stats.batting.balls));
  const discipline = bowling ? "bowling" : "batting";
  const rows = [];
  for (const key of new Set(phaseKeys)) {
    const split = splits?.[key];
    if (!split) continue;
    const label = PHASES[key];
    const stats = split[discipline];
    if (!stats.balls && !stats.runs && !stats.wickets) continue;
    rows.push(bowling
      ? [label, number(stats.balls), number(stats.wickets), rate(stats.economy)]
      : [label, number(stats.balls), number(stats.runs), rate(stats.strikeRate)]);
  }
  if (!rows.length) {
    return { title, phaseKeys, discipline, text: `${player.name} has no recorded ${discipline} data in the selected phase.` };
  }
  return {
    title, phaseKeys, discipline,
    text: "The splits use regulation overs 1–6 for the powerplay, 7–15 for the middle, and 16–20 for the death.",
    table: table(bowling
      ? ["Phase", "Legal balls", "Wickets", "Economy"]
      : ["Phase", "Balls faced", "Runs", "Strike rate"], rows),
  };
}

function buildRecent(player, question, season) {
  const title = `Recent recorded appearances · ${player.name}`;
  const recent = (player.recent ?? []).filter((match) => !season || Number(match.season) === season);
  const requestedCount = Number(question.match(/\b(?:last|past|latest) (\d+)\b/)?.[1] || 5);
  const matches = recent.slice(0, Math.max(1, requestedCount));
  if (!matches.length) {
    const seasonMatches = player.seasons?.[season]?.matches;
    const scope = season ? ` in ${season}` : "";
    const text = seasonMatches
      ? `${player.name} has ${number(seasonMatches)} recorded appearances in ${season}, outside this recent-match window. Ask for ${season} stats to see the season totals.`
      : `There are no recorded appearances for ${player.name}${scope}.`;
    return { title, text };
  }
  const seasonLabel = season ? ` from ${season}` : "";
  return {
    title,
    text: `Showing ${matches.length} recent recorded ${matches.length === 1 ? "appearance" : "appearances"}${seasonLabel}. A dash indicates no batting or bowling entry for that match.`,
    table: table(["Date", "Opponent", "Runs (balls)", "Wickets / Runs"], matches.map((match) => [
      dateFormat.format(new Date(match.date)), match.opponent,
      match.runs == null ? "—" : `${match.runs} (${match.balls})`,
      match.wickets == null ? "—" : `${match.wickets}/${match.bowlingRuns}`,
    ])),
  };
}

function buildComparison(players, season) {
  const stats = players.map((player) => season ? player.seasons?.[season] : player.stats);
  const label = season ? `${season} IPL season` : "IPL career";
  const missing = players.filter((_, index) => !stats[index]).map((player) => player.name);
  return {
    title: `Head to head · ${label}`,
    text: missing.length
      ? `Recorded appearances for the selected season are unavailable for ${missing.join(" and ")}.`
      : `These figures compare ${players[0].name} and ${players[1].name} over the same ${season ? "season" : "dataset period"}.`,
    table: table(["Metric", ...players.map((player) => player.name)], [
      ["Recorded appearances", ...stats.map((value) => number(value?.matches))],
      ["Batting innings", ...stats.map((value) => number(value?.batting.innings))],
      ["Runs", ...stats.map((value) => value?.batting.innings ? number(value.batting.runs) : "—")],
      ["Batting average", ...stats.map((value) => rate(value?.batting.average))],
      ["Batting strike rate", ...stats.map((value) => rate(value?.batting.strikeRate))],
      ["Bowling innings", ...stats.map((value) => number(value?.bowling.innings))],
      ["Wickets", ...stats.map((value) => value?.bowling.innings ? number(value.bowling.wickets) : "—")],
      ["Economy", ...stats.map((value) => rate(value?.bowling.economy))],
    ]),
  };
}

export function createPlayerChat(data, bios = {}) {
  const players = new Map(
    Object.entries(data.players ?? {}).map(([id, record]) => {
      const bio = bios[id] ?? {};
      const aliases = [...(record.aliases ?? []), ...(bio.aliases ?? [])];
      const player = { ...record, ...bio, id, name: bio.name ?? id, aliases };
      return [id, player];
    }),
  );
  const featured = Object.keys(bios).filter((id) => players.has(id));
  const playerIds = [...new Set([...featured, ...players.keys()])];
  const searchIndex = playerIds.map((id) => ({
    id,
    aliases: aliasesFor(players.get(id)).map((phrase) => ({ phrase, words: phrase.split(" ") })),
  }));
  const aliasOwners = new Map();
  for (const { id, aliases } of searchIndex) {
    for (const { phrase, words } of aliases) {
      if (phrase.length < 3) continue;
      const entry = aliasOwners.get(phrase) ?? { phrase, words, owners: [] };
      const { owners } = entry;
      owners.push(id);
      aliasOwners.set(phrase, entry);
    }
  }
  const aliasesByFirstWord = new Map();
  for (const alias of aliasOwners.values()) {
    const word = alias.words[0];
    const entries = aliasesByFirstWord.get(word) ?? [];
    entries.push(alias);
    aliasesByFirstWord.set(word, entries);
  }
  for (const aliases of aliasesByFirstWord.values()) {
    aliases.sort((a, b) => b.words.length - a.words.length);
  }

  function searchPlayers(query = "", limit = 8) {
    const phrase = normalize(query);
    if (!phrase) return playerIds.slice(0, limit).map((id) => players.get(id));
    const words = phrase.split(" ");
    const exact = [];
    const prefixes = [];
    const partial = [];
    for (const { id, aliases } of searchIndex) {
      if (aliases.some((alias) => alias.phrase === phrase)) exact.push(id);
      else if (aliases.some((alias) => alias.phrase.startsWith(phrase))) prefixes.push(id);
      else if (aliases.some((alias) => words.every((word) => alias.words.some((part) => part.startsWith(word))))) {
        partial.push(id);
      }
    }
    return [...exact, ...prefixes, ...partial].slice(0, limit).map((id) => players.get(id));
  }

  function readMentions(question) {
    const words = question.split(" ");
    const intentWords = [];
    const names = [];
    for (let index = 0; index < words.length; index += 1) {
      const alias = aliasesByFirstWord.get(words[index])?.find(({ words: parts }) => (
        parts.every((part, offset) => part === words[index + offset])
      ));
      if (!alias) {
        intentWords.push(words[index]);
        continue;
      }
      names.push(alias);
      // Keep request structure without treating name initials as intent words.
      intentWords.push("namedplayer");
      index += alias.words.length - 1;
    }
    return { names, intentPrompt: intentWords.join(" ") };
  }

  function answer(question, context = {}) {
    const prompt = normalize(question);
    const { names, intentPrompt } = readMentions(prompt);
    const ambiguous = names.find(({ owners }) => owners.length > 1);
    const referenced = [...new Set(names.filter(({ owners }) => owners.length === 1).map(({ owners }) => owners[0]))];
    const activeId = context.playerId ?? context.activePlayerId;
    const player = players.get(referenced[0] ?? activeId);
    const previousSeason = Number(context.season) || null;
    const comparingPair = referenced.length > 1 || (referenced.length === 0 && context.type === "compare");
    const { year, multiple, relative } = seasonFor(intentPrompt, comparingPair ? null : player, data.seasons ?? []);
    const topic = relative ? intentPrompt.replace(`${relative} season`, "") : intentPrompt;
    let type = inferType(topic);
    const followup = /^(?:and|what about|how about)\b/.test(topic);
    const periodOnly = /^(?:(?:and|what about|how about) )?(?:(?:in|for|during) )?(?:the )?(?:ipl )?20\d{2}(?: (?:ipl|season))*$/.test(topic.trim());
    const continueView = CONTEXTUAL_VIEWS.includes(context.type) && (
      (!referenced.length && year && !type) ||
      (!referenced.length && periodOnly) ||
      (followup && !type && context.type !== "compare")
    );
    if (continueView) type = context.type;
    if (referenced.length > 1 && /\bnamedplayer and namedplayer\b/.test(topic) && type !== "unavailable") type = "compare";
    if (!type && (year || referenced.length)) type = "summary";
    const explicitCareer = /\b(career|overall|all time|all seasons)\b/.test(topic);
    const switchedPlayer = referenced[0] && referenced[0] !== activeId;
    const comparingWithActive = /\b(he|she|him|her|them|this player)\b|^compare (?:to|with|against)\b|^(?:vs|versus|v)\b/.test(topic);
    const inheritsPeriod = continueView || (type === "compare" && comparingWithActive && referenced.length === 1);
    const season = year ?? (explicitCareer || (switchedPlayer && !inheritsPeriod) ? null : previousSeason);
    const base = { playerId: player?.id ?? null, season, suggestions: suggestionsFor(player) };

    if (type === "unavailable") {
      return { ...base, type: "help", text: "This chat covers historical IPL statistics, profiles, and comparisons. Forecasts and unpublished custom scores are planned separately." };
    }
    if (ambiguous) {
      const options = ambiguous.owners.slice(0, 4).map((id) => players.get(id).name).join(", ");
      return { ...base, type: "help", text: `Several players match “${ambiguous.phrase}”, including ${options}. Enter a full player name or choose one from the directory.` };
    }
    if (isMissingSubject(topic) || (type === "compare" && comparisonHasExtraNameWord(topic))) {
      return { ...base, type: "help", text: "I couldn't identify the requested player. Enter a full player name or choose one from the directory." };
    }
    if (multiple && type !== "seasons") {
      return { ...base, type: "help", text: "Choose one season for this question, or ask for a season-by-season breakdown." };
    }
    if (season && data.seasons?.length && !data.seasons.includes(season) && type !== "bio" && type !== "seasons") {
      const available = `${data.seasons[0]}–${data.seasons.at(-1)}`;
      return { ...base, type: "help", text: `The dataset covers IPL seasons ${available}. No statistics are available for ${season}.` };
    }
    if (type !== "compare" && /\bagainst\s+/.test(topic)) {
      return { ...base, type: "help", text: "Opponent-specific totals are unavailable. Try career or single-season statistics, or ask for a side-by-side player comparison." };
    }
    if (type === "compare") {
      let ids = referenced;
      const contextualComparison = comparingWithActive || !/\b(and|vs|versus|with|against|to)\b/.test(topic);
      if (names.length === 1 && contextualComparison && players.has(activeId) && ids[0] !== activeId) {
        ids = [activeId, ...ids];
      }
      if (!ids.length && (continueView || /\b(these players|those players|both|them|their)\b/.test(topic))) {
        ids = (context.playerIds ?? []).filter((id) => players.has(id));
      }
      if (ids.length !== 2) {
        return { ...base, type: "help", text: "Enter two different player names to compare, for example “Compare Virat Kohli and Rohit Sharma”." };
      }
      return { ...base, type, playerId: ids[0], playerIds: ids, ...buildComparison(ids.map((id) => players.get(id)), season) };
    }

    if (!player || !type) {
      return {
        ...base,
        type: "help",
        text: player
          ? `Try asking about ${player.name}’s career stats, biography, season stats, phase splits, or recent appearances.`
          : "Choose a player or include their name. You can ask for their bio, batting, bowling, seasons, recent form, or a player comparison.",
      };
    }
    if (type === "bio") return { ...base, type, ...buildBio(player) };
    if (type === "seasons") return { ...base, type, season: null, ...buildSeasons(player) };
    if (type === "phase") return { ...base, type, ...buildPhases(player, topic, season, context) };
    if (type === "recent") return { ...base, type, ...buildRecent(player, topic, season) };

    const stats = season ? player.seasons?.[season] : player.stats;
    if (!stats) {
      const coverage = data.seasons?.length ? ` Dataset seasons cover ${data.seasons[0]}–${data.seasons.at(-1)}.` : "";
      return { ...base, type: "help", text: `${player.name} has no recorded IPL appearance in ${season}.${coverage}` };
    }
    const label = season ? String(season) : "Career";
    if (type === "batting") return { ...base, type, ...buildBatting(player, stats, label) };
    if (type === "bowling") return { ...base, type, ...buildBowling(player, stats, label) };
    return { ...base, type: season ? "season" : "summary", ...buildSummary(player, stats, label) };
  }

  return { searchPlayers, answer, getPlayer: (id) => players.get(id) ?? null };
}
