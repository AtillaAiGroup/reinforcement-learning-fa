"""Allow ``python -m reinforcement_learning_fa`` as an alias for ``atillai-rl``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
