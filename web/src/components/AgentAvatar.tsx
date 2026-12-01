import { useState } from "react";
import { agentInitials, agentName, agentPortraitUrl, agentTint } from "../lib/display";

export function AgentAvatar({
  agent,
  side,
  size,
  decorative = false,
  className = "",
}: {
  agent: string | null | undefined;
  side?: "atk" | "def";
  size?: number;
  decorative?: boolean;
  className?: string;
}) {
  const url = agentPortraitUrl(agent);
  const [failedUrl, setFailedUrl] = useState<string | null>(null);

  const showImg = Boolean(url && failedUrl !== url);
  const label = agentName(agent || "");
  const cls = ["ts-agent-badge", showImg ? "has-portrait" : "tinted", side || "", className]
    .filter(Boolean)
    .join(" ");

  return (
    <span
      className={cls}
      title={label}
      style={{
        ...(size ? { width: size, height: size } : {}),
        ...(showImg ? {} : { background: agentTint(agent) }),
      }}
    >
      {showImg ? (
        <img
          src={url!}
          alt={decorative ? "" : label}
          draggable={false}
          decoding="async"
          onError={() => setFailedUrl(url)}
        />
      ) : (
        agentInitials(agent)
      )}
    </span>
  );
}
