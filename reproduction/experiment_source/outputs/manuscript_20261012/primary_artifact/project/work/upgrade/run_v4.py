from common import *
import sys
from residual_prior import install_for_scene,fresh_v4
source=(B/'run_confirmatory.py').read_text(encoding='utf-8')
source=source.replace("scene=args.scene\n chosen=", "scene=args.scene;install_for_scene(scene)\n chosen=")
source=source.replace("('tuning_time_corrected_'+scene)","('tuning_v4_'+scene)")
source=source.replace("starts=fresh_starts(d)","starts=fresh_v4(d)")
source=source.replace("scenarios", "scenarios")
source=source.replace("three metadata-selected untouched test episodes; exclusion margin 24 windows around old first/middle/last development episodes", "new metadata-only test episodes; separation >=24 windows from v3 and old development episodes; exact clipping integrals and public initialization")
source=source.replace("records=draw_records(truth,mu,d,world,seed+block*23+w*101)","chosen_world=chosen[str(world['eps'])]\n    records=draw_records(truth,mu,d,world,seed+block*23+w*101)")
source=source.replace("**chosen[name]","**chosen_world[name]").replace("**chosen['OSCAR']","**chosen_world['OSCAR']").replace("world,chosen['OSCAR'],seed","world,chosen_world['OSCAR'],seed")
exec(compile(source,str(B/'run_v4.py'),'exec'),{'__name__':'__main__','__file__':str(B/'run_v4.py'),'install_for_scene':install_for_scene,'fresh_v4':fresh_v4})
