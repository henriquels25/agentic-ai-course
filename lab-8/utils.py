"""Console logging helpers for the sunglasses campaign agents."""


def log_final_summary(content: str) -> None:
    """Print an agent's final result."""
    print(f"\nFinal summary:\n{content.strip()}\n")


def log_agent_title(title: str, icon: str = "🕵️‍♂️") -> None:
    """Print an agent heading."""
    print(f"\n{icon} {title}")
