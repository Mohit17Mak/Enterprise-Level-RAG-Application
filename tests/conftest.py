import sys

# Prevent half-initialized pandas imports (e.g. under Windows App Control) from
# breaking logfire's optional type_to_schema() introspection during offline tests.
if "pandas" not in sys.modules:
    sys.modules["pandas"] = None  # type: ignore[assignment]
