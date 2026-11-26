import os

from .base import UsageProvider
from .c import CUsageProvider
from .python import PythonUsageProvider


def get(language: str, path: os.PathLike | str = ".") -> UsageProvider:
    """Create the language's usage provider for the given checkout.

    Args:
        language: Case-insensitive provider name, either "c" or "python".
        path: Path to the source repository. Defaults to the current directory.

    Returns:
        A provider ready to start when its first lookup is requested.

    Raises:
        ValueError: The language has no registered provider.
        FileNotFoundError: The directory or language server executable is missing.
        NotADirectoryError: The supplied path is not a directory.
    """
    for provider in (CUsageProvider, PythonUsageProvider):
        if language.lower() == provider.language_id:
            return provider(path)
    raise ValueError(f"Unsupported LSP language {language!r}. Available: c, python")
