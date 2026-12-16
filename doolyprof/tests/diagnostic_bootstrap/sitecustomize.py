"""Opt-in diagnostic subprocess bootstrap; inert outside its private PYTHONPATH."""
import os
if os.environ.get('DOOLY_DIAGNOSTIC_CONFIG'):
    import json
    import runpy
    import sys
    from pathlib import Path
    try:
        cfg = json.loads(Path(os.environ['DOOLY_DIAGNOSTIC_CONFIG']).read_text())
        # Preserve original memory/context patches. Absence must not silently
        # launch an unrestricted full sweep with different startup conditions.
        campaign_hook = Path(cfg['runner']) / 'sitecustomize.py'
        if not campaign_hook.is_file():
            raise RuntimeError('Original campaign sitecustomize.py is missing')
        runpy.run_path(str(campaign_hook), run_name='_original_campaign_sitecustomize')
        sys.path.insert(0, cfg['diagnostic_tests'])
        import diagnostic_hooks
        diagnostic_hooks.install(cfg)
    except Exception:
        import traceback
        sys.stderr.write('Diagnostic bootstrap failed; refusing uninstrumented execution.\n')
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(86)
