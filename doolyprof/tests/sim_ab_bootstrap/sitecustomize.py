"""Private experiment bootstrap; inert without its dedicated environment flag."""
import os
if os.environ.get('DOOLY_ATTENTION_AB_CONFIG'):
    try:
        import json
        from pathlib import Path
        import sys
        cfg=json.loads(Path(os.environ['DOOLY_ATTENTION_AB_CONFIG']).read_text())
        sys.path.insert(0,cfg['repo'])
        from doolyprof.tests.sim_attention_ab_hooks import install
        install(cfg)
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(86)
