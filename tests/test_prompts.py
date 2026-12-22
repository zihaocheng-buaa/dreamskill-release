"""Check that production prompts remain generic across benchmark personas."""

from importlib import import_module
import pkgutil
import re
from pathlib import Path

import dreamskill.prompts as prompts


def test_production_prompts_do_not_include_persona_specific_examples():
    assert not list(Path(prompts.__file__).parent.glob("*.md"))
    banned = re.compile(
        r"western|cowboy|k-drama|kdrama|pollen|rhinitis|skating|skate|ukrainian|asthma|portland|pickup|optometrist|ghost town",
        re.IGNORECASE,
    )
    prompts_checked = []
    for info in pkgutil.iter_modules(prompts.__path__, f"{prompts.__name__}."):
        module = import_module(info.name)
        for name, content in vars(module).items():
            if name.endswith("_PROMPT"):
                assert isinstance(content, str) and content.strip()
                assert not banned.search(content), f"{info.name}.{name} contains a persona-specific term"
                prompts_checked.append(name)
    assert prompts_checked
