"""Agent name keys for joins between roster, replay and model evidence."""


def agent_key(name):
    """Match the KAY/O display name to its model label; preserve other values."""
    if isinstance(name, str) and name.casefold() in ('kay/o', 'kayo'):
        return 'kayo'
    return name
