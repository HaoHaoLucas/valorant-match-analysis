"""Agent name keys for joins between roster, replay and model evidence."""


def agent_key(name):
    """Match roster display names to their corresponding model labels."""
    if isinstance(name, str):
        lower = name.casefold()
        if lower in ('kay/o', 'kayo'):
            return 'kayo'
        if lower == 'hush' or name == '遐思':
            return 'hush'
    return name
