import re


def map_key(value):
    value = str(value or "").strip().casefold()
    return re.sub(r"(?:^\d+\s*:\s*|\s*\d+\s*:$|\s+-$)", "", value).strip()


def steps(text):
    result = []
    for token in (text or "").split(";"):
        match = re.fullmatch(r"(.+?)\s+(ban|pick)\s+([\w-]+)", token.strip(), re.I)
        if match:
            team, action, name = match.groups()
        else:
            match = re.fullmatch(r"([\w-]+)\s+remains", token.strip(), re.I)
            if not match:
                continue
            team, action, name = "", "decider", match[1]
        result.append(dict(team=team, action=action.lower(), map_name=map_key(name)))
    return result
