"""CLI entry point, also used by the local control panel."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import webbrowser
from evsim.config import ConfigError, ROOT, read_config


def main(argv=None):
    parser = argparse.ArgumentParser(description="PyBaMM EV plant -> OBD CSV")
    parser.add_argument("--config", default=str(ROOT / "configs/m50t_dfn.json"))
    parser.add_argument("--output", help="New run directory; never overwritten")
    parser.add_argument("--open", action="store_true", help="Open offline report")
    args = parser.parse_args(argv)
    try:
        config = read_config(args.config)
        output = (Path(args.output).resolve() if args.output else
                  ROOT / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        if output.exists():
            raise ConfigError(f"Output already exists: {output}")
        from evsim.simulator import run_simulation
        from evsim.export import export_run
        result = run_simulation(config, progress=lambda text: print(text, flush=True))
        export_run(result, output)
        from evsim.public_output import finalize_public_output
        finalize_public_output(output)
        print(f"RESULT {output}", flush=True)
        print(f"STATUS {result['status']}", flush=True)
        if args.open:
            webbrowser.open((output / "report.html").as_uri())
        return 0
    except (ConfigError, ValueError, OSError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
