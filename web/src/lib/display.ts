/** Display names only; never use labels to join identities across sources. */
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
export const agentName = (name: string) => agents[name.toLowerCase()] || name;
export const mapName = (name: string) => maps[name.toLowerCase()] || name;
