"""Generate an S0-only, read-only acquisition plan for the parent local inventory."""

import yaml
from spec import SOURCE, TASKS, WORK

if __name__ == "__main__":
    WORK.mkdir(mode=0o700, exist_ok=False)
    config = yaml.safe_load((SOURCE / "acquisition.yaml").read_text())
    config["tasks"] = list(TASKS)
    config["structures"] = {"S0": True}
    config["snapshot"] = str(WORK / "never-publish")
    (WORK / "local.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
