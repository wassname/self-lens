// Subtle top-25 readout word highlighter for both <think> plain text and rendered Markdown HTML.
// Matches whole words (with light inflection matching on >=5-char ASCII words) while skipping HTML tags
// and common English stopwords so only genuine semantic readout hits are underlined. — PI/Gemini 4 Neon

const STOP = new Set([
  "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her", "was", "one", "our",
  "out", "has", "his", "how", "its", "may", "new", "now", "old", "see", "two", "way", "who", "did",
  "get", "let", "put", "say", "she", "too", "use", "that", "this", "with", "from", "they", "will",
  "would", "there", "their", "what", "about", "which", "when", "make", "like", "time", "just", "know",
  "take", "into", "year", "your", "good", "some", "could", "them", "than", "then", "only", "come",
  "over", "also", "back", "after", "even", "most", "more", "very", "much", "such", "here", "well",
  "still", "should", "being", "these", "those", "where", "while", "does", "have", "been", "were",
]);

const escHtml = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const escRx = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

function stemOf(w) {
  const lw = w.toLowerCase();
  if (lw.length < 5 || !/^[a-z]+$/.test(lw)) return lw;
  return lw.replace(/(?:ing|tion|sion|ment|ness|able|ible|ious|ous|ful|less|ity|ies|ied|ers|est|ed|es|ly|er|s)$/, "");
}

export function buildHighlighter(r25, fallback, layer = 24, outTag = "L56 later") {
  const wPos = (r25?.w_pos ?? fallback?.readout?.plus ?? []).map((w) => w.trim());
  const wNeg = (r25?.w_neg ?? fallback?.readout?.minus ?? []).map((w) => w.trim());
  const rPos = (r25?.r_pos ?? fallback?.self?.plus ?? []).map((w) => w.trim());
  const rNeg = (r25?.r_neg ?? fallback?.self?.minus ?? []).map((w) => w.trim());

  // Map normalized token/stem -> { sign: "+"|"−", word, sources: [] }
  const info = new Map();
  const addList = (list, sign, srcTag) => {
    list.forEach((raw, idx) => {
      const w = raw.trim();
      const lw = w.toLowerCase();
      if (!w || STOP.has(lw)) return;
      const isAscii = /^[a-z]+$/i.test(w);
      if (isAscii && w.length < 3) return;
      if (!isAscii && w.length < 2) return;
      const key = isAscii ? stemOf(lw) : lw;
      if (isAscii && key.length < 3) return;
      const prev = info.get(key);
      const label = `${srcTag} #${idx + 1} "${w}"`;
      if (!prev) info.set(key, { sign, word: w, isAscii, sources: [label] });
      else if (prev.sign === sign && prev.sources.length < 3) prev.sources.push(label);
    });
  };
  addList(wPos, "+", `L${layer} write`);
  addList(rPos, "+", outTag);
  addList(wNeg, "-", `L${layer} write`);
  addList(rNeg, "-", outTag);

  if (!info.size) return null;

  // Build one combined regex: ASCII stems match whole words starting with stem + optional inflection; non-ASCII exact.
  const asciiParts = [];
  const otherParts = [];
  for (const [key, entry] of info) {
    if (entry.isAscii) {
      asciiParts.push(key.length >= 4 ? `${escRx(key)}[a-z]{0,5}` : escRx(key));
    } else {
      otherParts.push(escRx(key));
    }
  }
  const chunks = [];
  if (asciiParts.length) chunks.push(`\\b(?:${asciiParts.sort((a, b) => b.length - a.length).join("|")})\\b`);
  if (otherParts.length) chunks.push(`(?:${otherParts.sort((a, b) => b.length - a.length).join("|")})`);
  const rx = new RegExp(chunks.join("|"), "gi");

  function lookup(matchText) {
    const lw = matchText.toLowerCase();
    if (STOP.has(lw)) return null;
    if (info.has(lw)) return info.get(lw);
    const st = stemOf(lw);
    if (info.has(st)) return info.get(st);
    // Prefix fallback for 4+ char stems
    for (const [k, entry] of info) {
      if (entry.isAscii && k.length >= 4 && lw.startsWith(k) && lw.length - k.length <= 5) return entry;
    }
    return null;
  }

  return { rx, lookup };
}

function highlightSegment(escapedText, hl, counts) {
  hl.rx.lastIndex = 0;
  return escapedText.replace(hl.rx, (m) => {
    const hit = hl.lookup(m);
    if (!hit) return m;
    if (hit.sign === "+") counts.pos++;
    else counts.neg++;
    const cls = hit.sign === "+" ? "hl-pos" : "hl-neg";
    const tip = escHtml(`${hit.sign === "+" ? "+" : "−"} readout: ${hit.sources.join(" · ")}`);
    return `<mark class="${cls}" title="${tip}">${m}</mark>`;
  });
}

export function highlightPlain(text, hl) {
  const escaped = escHtml(text ?? "");
  if (!hl || !escaped) return { html: escaped, pos: 0, neg: 0 };
  const counts = { pos: 0, neg: 0 };
  const html = highlightSegment(escaped, hl, counts);
  return { html, ...counts };
}

export function highlightHtml(htmlStr, hl) {
  if (!hl || !htmlStr) return { html: htmlStr ?? "", pos: 0, neg: 0 };
  const counts = { pos: 0, neg: 0 };
  // Split on HTML tags so we NEVER touch tag names or attributes
  const html = htmlStr.replace(/(<[^>]+>)|([^<]+)/g, (full, tag, txt) =>
    tag ? tag : highlightSegment(txt, hl, counts)
  );
  return { html, ...counts };
}
