// Repetition-loop check, ported unchanged from the approved reader (scripts/scratch/self_lens/atlas/reader.js).
// True when a block of 1-96 characters repeats at least eight times and spans 64+ characters with letters or
// 256+ without; line-initial list numbers and whitespace changes are ignored. — PI/GPT-6.3 Astra
export function hasLoop(raw) {
  const text = raw.replace(/^([ \t]*)\d+([.)][ \t]+)/gm, "$1#$2").replace(/\s+/gu, " ");
  if (text.match(/(.{1,96}?)\1{7,}/gsu)?.some((s) => s.length >= 256 || (s.length >= 64 && /\p{L}/u.test(s)))) return true;
  // Sample a 96-character anchor, then verify all eight complete copies, including the part before the anchor.
  for (let i = 0; i + 7 * 97 < text.length; i += 96) {
    const anchor = text.slice(i, i + 96);
    for (let j = text.indexOf(anchor, i + 97); j >= 0 && i + 7 * (j - i) < text.length; j = text.indexOf(anchor, j + 1)) {
      const block = text.slice(i, j);
      if (!text.startsWith(block.repeat(7), i)) continue;
      let start = i;
      while (start > 0 && i - start < 96 && text[start - 1] === text[start - 1 + block.length]) start--;
      if (text.startsWith(text.slice(start, start + block.length).repeat(8), start)) return true;
    }
  }
  return false;
}

// Thinking before the first </think>, answer after it (Qwen3 thinking prompts always open <think> once).
export function splitReply(text) {
  const i = text.indexOf("</think>");
  if (i < 0) return { thinking: text.replaceAll("<think>", "").trim(), answer: "", multiple: false };
  const thinking = text.slice(0, i).replaceAll("<think>", "").trim();
  const rest = text.slice(i + "</think>".length);
  const answer = rest.replaceAll("</think>", "").replaceAll("<think>", "").trim();
  return { thinking, answer, multiple: rest.includes("</think>") };
}
