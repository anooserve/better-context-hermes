import sys
from pathlib import Path

# Engine imports agent.context_engine.contract from the Hermes checkout.
sys.path.insert(0, "/home/andrew/.hermes/hermes-agent")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib.util  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_NAME = "better_context_reduce_pkg"
if _NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        _NAME, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_NAME] = mod
    spec.loader.exec_module(mod)
