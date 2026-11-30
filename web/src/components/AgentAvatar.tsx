import { useEffect, useState } from "react";
import { agentInitials, agentName, agentPortraitUrl, agentTint } from "../lib/display";

export function AgentAvatar({
  agent,
  side,
  size,
  className = "",
}: {
  agent: string | null | undefined;
  side?: "atk" | "def";
  size?: number;
  className?: string;
}) {
  const url = agentPortraitUrl(agent);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
  }, [url]);

  const showImg = Boolean(url && !failed);
  const cls = ["ts-agent-badge", showImg ? "has-portrait" : "tinted", side || "", className]
    .filter(Boolean)
    .join(" ");

  return (
    <span
      className={cls}
      title={agentName(agent || "")}
      style={{
        ...(size ? { width: size, height: size } : {}),
        background: showImg ? "#181c24" : agentTint(agent),
      }}
    >
      {showImg ? (
        <img
          src={url!}
          alt=""
          draggable={false}
          loading="lazy"
          onError={() => setFailed(true)}
        />
      ) : (
        agentInitials(agent)
      )}
    </span>
  );
}
