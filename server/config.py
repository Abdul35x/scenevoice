"""Tiny config loader for flat key: value YAML files. No dependencies."""


def load_config(path):
    config = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            value = value.strip()
            for caster in (int, float):
                try:
                    value = caster(value)
                    break
                except ValueError:
                    pass
            config[key.strip()] = value
    return config
