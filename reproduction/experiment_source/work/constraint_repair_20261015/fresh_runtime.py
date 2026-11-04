from core import s
from supplement_runtime import *
OUT=ROOT/'outputs/constraint_repair_20261015/fresh'
def save(path,obj):
    path=Path(path);assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=p.json_default),encoding='utf8')
