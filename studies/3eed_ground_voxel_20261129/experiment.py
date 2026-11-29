"""Run the matched 3EED geometry study and export its results."""
from importlib.util import module_from_spec, spec_from_file_location
import sys

import pipeline


def prior_tool(name):
    # Several historical experiments use these short module names.
    spec = spec_from_file_location(f"prior_depth_{name}", pipeline.PRIOR / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    if sys.argv[1:] == ["timing"]:
        pipeline.setup()
        prior_tool("measure").run()
    elif sys.argv[1:] == ["report"]:
        pipeline.setup()
        from export import report

        report(prior_tool("report"))
    else:
        pipeline.main()


if __name__ == "__main__":
    main()
