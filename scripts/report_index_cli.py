"""Command dispatch boundary for the maintained normalizer entry point.

The callable and its domain error type are injected to avoid importing the
compatibility facade. Input, policy, row and rendering owners are internal
modules; command orchestration and compatible exports stay in the facade.
Importing this module does not run a command, inspect Git, or read or write evidence.
"""

from collections.abc import Callable
import sys


def run(main: Callable[[], int], error_type: type[Exception]) -> int:
    """Preserve normalizer status/diagnostics; propagate non-domain exceptions."""
    try:
        return main()
    except error_type as error:
        print(f"normalize-report-index: {error}", file=sys.stderr)
        return 1
