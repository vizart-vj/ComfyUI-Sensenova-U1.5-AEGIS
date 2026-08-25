"""Source invariants for v1.5.10 literal shared-core lifecycle."""
from pathlib import Path
src = (Path(__file__).parent / "runtime.py").read_text(encoding="utf-8")
assert "clone = copy.copy(self)" in src
assert "return self._core.model" in src
assert "self._core.model = value" in src
assert "return self._core.tokenizer" in src
assert "self._core.tokenizer = value" in src
assert "loaded.model is self.patcher" in src
assert "self._sensenova_core = core" in src
assert "load_runtime(" in src and "register=False" in src
assert "_ACTIVE_CORES" not in src
assert "release_view" not in src
print("[OK] copy.copy LoRA clone")
print("[OK] shared core model/tokenizer properties")
print("[OK] shared patcher identity registration")
print("[OK] strong patcher -> core lifecycle")
print("[OK] register=False lazy reload")
