/** Display names and formatting helpers; never use labels to join identities across sources. */

const agents: Record<string, string> = {
  astra: "星礈", breach: "铁臂", brimstone: "炼狱", chamber: "尚勃勒", clove: "暮蝶",
  cypher: "零", deadlock: "钢锁", fade: "黑梦", gekko: "盖可", harbor: "海神", iso: "壹决",
  jett: "捷风", kayo: "KAY/O", "kay/o": "KAY/O", killjoy: "奇乐", neon: "霓虹", omen: "幽影",
  phoenix: "不死鸟", raze: "雷兹", reyna: "芮娜", sage: "贤者", skye: "斯凯", sova: "猎枭",
  tejo: "钛狐", viper: "蝰蛇", vyse: "维斯", waylay: "幻棱", yoru: "夜露",
};

const maps: Record<string, string> = Object.fromEntries(
  ["Ascent", "Bind", "Breeze", "Fracture", "Haven", "Icebox", "Lotus", "Pearl", "Split", "Summit", "Sunset", "Corrode", "Abyss"]
    .map(name => [name.toLowerCase(), name]),
);

const KNOWN_TEAM_TAGS: Record<string, string> = {
  "wolves esports": "WOL",
  "titan esports club": "TEC",
  "edward gaming": "EDG",
  "funplus phoenix": "FPX",
  "dragon ranger gaming": "DRG",
  "bilibili gaming": "BLG",
  "trace esports": "TE",
  "jd gaming": "JDG",
  "all gamers": "AG",
  "nova esports": "NOVA",
  "tyloo": "TYL",
  "xi lai gaming": "XLG",
  "team heretics": "TH",
  "fnatic": "FNC",
  "team liquid": "TL",
  "team vitality": "VIT",
  "karmine corp": "KC",
  "fut esports": "FUT",
  "bbl esports": "BBL",
  "natus vincere": "NAVI",
  "giantx": "GX",
  "gentle mates": "M8",
  "paper rex": "PRX",
  "gen.g": "GEN",
  "drx": "DRX",
  "t1": "T1",
  "rex regum qeon": "RRQ",
  "talon esports": "TLN",
  "zeta division": "ZETA",
  "detonation focusme": "DFM",
  "global esports": "GE",
  "sentinels": "SEN",
  "g2 esports": "G2",
  "leviatán": "LEV",
  "leviatan": "LEV",
  "kru esports": "KRU",
  "krü esports": "KRU",
  "nrg": "NRG",
  "cloud9": "C9",
  "100 thieves": "100T",
  "loud": "LOUD",
  "furia": "FUR",
  "mibr": "MIBR",
  "evil geniuses": "EG",
  "2game esports": "2G",
};

export const agentName = (name: string) => agents[(name || "").toLowerCase()] || name || "—";
export const mapName = (name: string) => maps[(name || "").toLowerCase()] || name;

export function teamTag(name: string | null | undefined): string {
  const clean = (name || "").trim();
  if (!clean) return "—";
  const known = KNOWN_TEAM_TAGS[clean.toLowerCase()];
  if (known) return known;
  if (/^[A-Z0-9]{2,5}$/.test(clean)) return clean;
  const words = clean
    .replace(/\b(esports|gaming|club|team)\b/gi, "")
    .trim()
    .split(/[\s._-]+/)
    .filter(Boolean);
  if (words.length >= 2) {
    return words
      .map(w => w[0])
      .join("")
      .slice(0, 4)
      .toUpperCase();
  }
  const base = words[0] || clean;
  return base.slice(0, 3).toUpperCase();
}

export function formatClock(ms: number, precision = 1): string {
  const safe = Number.isFinite(ms) ? Math.max(0, ms) : 0;
  const unit = 10 ** precision;
  const ticks = Math.round((safe / 1000) * unit);
  const seconds = Math.floor(ticks / unit);
  const suffix = precision > 0 ? "." + String(ticks % unit).padStart(precision, "0") : "";
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}${suffix}`;
}

export function formatRoundNum(n: number): string {
  return `R${String(n).padStart(2, "0")}`;
}

export function winTypeLabel(winType: string | null | undefined): string {
  const table: Record<string, string> = {
    opponentEliminated: "全歼",
    bombDefused: "拆包",
    bombExploded: "引爆",
    timeExpired: "超时",
  };
  return (winType && table[winType]) || winType || "—";
}

export function eventTypeLabel(type: string): string {
  const table: Record<string, string> = {
    kill: "击杀",
    plant: "下包",
    defuse: "拆包",
    explode: "引爆",
    ability: "施放",
    clutch: "进入残局",
    end: "回合结束",
  };
  return table[type] || type;
}

export function agentKey(agent: string | null | undefined): string {
  return (agent || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "");
}

export function agentPortraitUrl(agent: string | null | undefined): string | null {
  const key = agentKey(agent);
  return key ? `/agents/${key}.png` : null;
}

export function agentInitials(agent: string | null | undefined): string {
  const clean = (agent || "").trim();
  if (!clean) return "?";
  const key = agentKey(clean);
  if (key === "kayo") return "K";
  const cn = agents[key] || agents[clean.toLowerCase()];
  if (cn) return cn.slice(0, 1);
  return clean.slice(0, 2).toUpperCase();
}

const AGENT_TINTS: Record<string, string> = {
  astra: "#7c5cbf",
  breach: "#b46b3a",
  brimstone: "#b55d3c",
  chamber: "#b3904c",
  clove: "#a5649d",
  cypher: "#6e8599",
  deadlock: "#6b7e96",
  fade: "#5c6c8c",
  gekko: "#7ba64e",
  harbor: "#3c8c9c",
  iso: "#7e6bc4",
  jett: "#5d99b8",
  kayo: "#5b7da6",
  "kay/o": "#5b7da6",
  killjoy: "#bfa03f",
  neon: "#3e82cc",
  omen: "#5d68a6",
  phoenix: "#c4713b",
  raze: "#c47a3b",
  reyna: "#9e54a8",
  sage: "#4ba693",
  skye: "#5b9e6d",
  sova: "#4b7db8",
  tejo: "#b5854b",
  viper: "#3d9663",
  vyse: "#7b6ea8",
  waylay: "#4f9cb5",
  yoru: "#4c6bc4",
};

export function agentTint(agent: string | null | undefined): string {
  const key = (agent || "").trim().toLowerCase();
  return AGENT_TINTS[key] || "#384152";
}

const WEAPONS: Record<string, string> = {
  bandit: "经典",
  classic: "经典",
  shorty: "短管",
  frenzy: "狂怒",
  ghost: "鬼魅",
  sheriff: "正义",
  stinger: "蜂刺",
  spectre: "骇灵",
  bucky: "雄鹿",
  judge: "判官",
  bulldog: "獠犬",
  guardian: "戍卫",
  phantom: "幻影",
  vandal: "狂徒",
  marshal: "飞将",
  outlaw: "莽侠",
  operator: "冥驹",
  ares: "战神",
  odin: "奥丁",
  knife: "近战",
  spike: "爆能器",
};

const ABILITIES: Record<string, string> = {
  "dark-cover": "黑瘴",
  paranoia: "暗影侵袭",
  "shrouded-step": "践影",
  "poison-cloud": "瘴云",
  "toxic-screen": "毒幕",
  "snake-bite": "蛇吻",
  "recon-bolt": "寻敌箭",
  "shock-bolt": "电击箭",
  "owl-drone": "无人机",
  trapwire: "绊线",
  "cyber-cage": "囚笼",
  spycam: "监控",
  "barrier-orb": "玉城",
  "slow-orb": "薄冰",
  "healing-orb": "逢春",
  "relay-bolt": "弹球",
  "fast-lane": "通道",
  "high-gear": "疾驰",
  flashpoint: "闪光",
  "fault-line": "震荡",
  aftershock: "余震",
  "sky-smoke": "空烟",
  incendiary: "燃烧弹",
  "stim-beacon": "信标",
  cloudburst: "瞬云",
  updraft: "凌空",
  tailwind: "逐风",
  "boom-bot": "花车",
  "blast-pack": "炸药包",
  "paint-shells": "彩雷",
  alarmbot: "警报器",
  nanoswarm: "蜂群",
  turret: "炮台",
  haunt: "诡眼",
  seize: "幽爪",
  prowler: "噬影",
  "guiding-light": "指引之光",
  trailblazer: "辟林之虎",
  regrowth: "愈生之息",
  "zero-point": "零点",
  "flash-drive": "闪光弹",
  "frag-ment": "手雷",
  meddle: "干预",
  ruse: "诡计",
  "pick-me-up": "提神",
  dizzy: "丢丢",
  wingman: "皮蛋",
  "mosh-pit": "嗨爆",
  "gravity-well": "重力井",
  "nova-pulse": "脉冲",
  nebula: "星云",
  blindside: "盲点",
  gatecrash: "不请自来",
  fakeout: "出其不意",
  trademark: "商标",
  headhunter: "猎头",
  rendezvous: "闪转自如",
  cove: "海湾",
  "high-tide": "高潮",
  cascade: "瀑流",
  gravnet: "重力网",
  "sonic-sensor": "声波",
  "barrier-mesh": "屏障网",
  "arc-rose": "电弧玫瑰",
  shear: "剪切",
  razorvine: "剃刀藤",
  "guided-salvo": "齐射",
  "stealth-drone": "隐形机",
  "special-delivery": "专递",
  "hot-hands": "火热手感",
  blaze: "火冒三丈",
  bladestorm: "飓刃",
  "blade-storm": "飓刃",
  showstopper: "晚安焰火",
  "hunters-fury": "狂猎之怒",
  "orbital-strike": "天基光束",
};

function normalizeSlug(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/['’]/g, "")
    .replace(/[\s_]+/g, "-");
}

export function weaponName(weapon: string | null | undefined): string {
  const clean = (weapon || "").trim().toLowerCase();
  if (!clean) return "";
  const slug = normalizeSlug(clean);
  return WEAPONS[clean] || WEAPONS[slug] || ABILITIES[clean] || ABILITIES[slug] || weapon || "";
}

export function abilityName(ability: string | null | undefined): string {
  const clean = (ability || "").trim().toLowerCase();
  if (!clean) return "";
  const slug = normalizeSlug(clean);
  return ABILITIES[clean] || ABILITIES[slug] || clean.replace(/-/g, " ");
}

export function formatCredits(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return value.toLocaleString("en-US");
}
