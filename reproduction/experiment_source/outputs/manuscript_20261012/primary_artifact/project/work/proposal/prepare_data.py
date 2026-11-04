"""Download UCI sensing proxies and audit local resources; no package installation."""
import ctypes
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import urllib.request
import zipfile

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
DATA.mkdir(parents=True, exist_ok=True)
DATASETS = [
    dict(key='beijing', uci_id=501, title='Beijing Multi-Site Air Quality',
         doi='10.24432/C5RK5G', page='https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data',
         download='https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip',
         fields=['PM2.5','PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','wd','WSPM','station','year','month','day','hour'],
         original_design='12 fixed nationally controlled stations; hourly 2013-03-01 to 2017-02-28',
         proposed_proxy='Environmental field map, simulated mobile reporting/participation protocol',
         split='Train 2013-2014, validation 2015, test 2016-2017; fit normalization only on training. Purge forecast/imputation window overlap around boundaries.'),
    dict(key='metro', uci_id=492, title='Metro Interstate Traffic Volume',
         doi='10.24432/C5X60B', page='https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume',
         download='https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip',
         fields=['holiday','temp','rain_1h','snow_1h','clouds_all','weather_main','weather_description','date_time','traffic_volume'],
         original_design='One fixed MN DoT ATR 301 traffic station; hourly Minneapolis-St Paul westbound I-94, 2012-2018',
         proposed_proxy='Roadside traffic time series, simulated workers; no spatial traffic-network claims',
         split='Deduplicate timestamps before split (weather description generates duplicates); aggregate traffic by mean within hour, then chronological train 60%, validation 20%, test 20%. Fit scaler on training only.'),
    dict(key='occupancy', uci_id=357, title='Occupancy Detection',
         doi='10.24432/C5X01N', page='https://archive.ics.uci.edu/dataset/357/occupancy+detection',
         download='https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip',
         fields=['date','Temperature','Humidity','Light','CO2','HumidityRatio','Occupancy'],
         original_design='One office room, minute measurements; occupancy ground truth from timestamped images; three supplied train/test files',
         proposed_proxy='Indoor environment reconstruction and downstream occupancy, simulated contributors; not real mobile crowd traces',
         split='Concatenate source files, deduplicate timestamps, sort date; chronological 60/20/20 split with no cross-boundary windows. Do not use provided split blindly, since datatest precedes datatraining chronologically.'),
    dict(key='ujiindoorloc', uci_id=310, title='UJIIndoorLoc',
         doi='10.24432/C5MS59', page='https://archive.ics.uci.edu/dataset/310/ujiindoorloc',
         download='https://archive.ics.uci.edu/static/public/310/ujiindoorloc.zip',
         fields=['WAP001..WAP520','LONGITUDE','LATITUDE','FLOOR','BUILDINGID','SPACEID','RELATIVEPOSITION','USERID','PHONEID','TIMESTAMP'],
         original_design='19937 train/reference and 1111 test Wi-Fi fingerprint records; 3 buildings, multiple floors; anonymous user/device identifiers and capture timestamps; 2013 controlled smartphone collection',
         proposed_proxy='Real mobile-phone contributed Wi-Fi fingerprints, privacy-preserving radio-map completion. USERID is meaningful in training; test USERID 0 is a pooled validation label, not one known person. Do not assume natural continuous trajectories.',
         split='Keep official validation/test untouched; create validation by user/session-group holdout within official training; avoid nearly identical adjacent fingerprints crossing groups. Signal 100 means AP not detected, not numerical RSSI. Not-detected AP mask is separate from participant mask.')
]

def memory():
    class Mem(ctypes.Structure):
        _fields_ = [('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),('avail',ctypes.c_ulonglong),('totalpage',ctypes.c_ulonglong),('availpage',ctypes.c_ulonglong),('totalvirtual',ctypes.c_ulonglong),('availvirtual',ctypes.c_ulonglong),('availext',ctypes.c_ulonglong)]
    m=Mem(); m.length=ctypes.sizeof(Mem)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {'physical_gib':m.total/2**30,'available_gib':m.avail/2**30}

def safe_extract(data, target):
    target.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for member in z.infolist():
            final=(target/member.filename).resolve()
            if not final.is_relative_to(target.resolve()):
                raise RuntimeError('Zip path traversal rejected')
        z.extractall(target)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as reg:
            cpu=winreg.QueryValueEx(reg,'ProcessorNameString')[0]
    except Exception as e:
        cpu=platform.processor()
    audit={'created_local_date':'2026-10-07','python':sys.version,'python_executable':sys.executable,'logical_cpu_count':os.cpu_count(),'cpu':cpu,'memory':memory(),'libraries':{},'gpu_query':{},'datasets':[]}
    for name in ['numpy','pandas','torch','scipy','sklearn','matplotlib','requests']:
        if importlib.util.find_spec(name):
            try:
                module=__import__(name)
                audit['libraries'][name]=getattr(module,'__version__','available')
            except Exception as e: audit['libraries'][name]='present but import error: '+str(e)
        else: audit['libraries'][name]=None
    try:
        audit['gpu_query']['nvidia_smi']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
    except Exception as e: audit['gpu_query']['error']=str(e)
    print(json.dumps({k:v for k,v in audit.items() if k!='datasets'},indent=2),flush=True)
    for spec in DATASETS:
        entry=dict(spec, license='CC BY 4.0, confirmed on official UCI dataset page 2026-10-07', retrieval_date='2026-10-07')
        raw=DATA/(spec['key']+'.zip')
        try:
            if not raw.exists():
                with urllib.request.urlopen(spec['download'], timeout=60) as response:
                    raw.write_bytes(response.read())
            entry.update(raw_file=str(raw),raw_bytes=raw.stat().st_size,raw_sha256=sha(raw))
            target=DATA/spec['key']
            safe_extract(raw.read_bytes(),target)
            for nested in list(target.rglob('*.zip')):
                safe_extract(nested.read_bytes(),nested.with_suffix(''))
            entry['extracted_files']=[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(target.rglob('*')) if p.is_file()]
            entry['status']='downloaded'
            print(spec['key'],raw.stat().st_size, len(entry['extracted_files']),flush=True)
        except Exception as e:
            entry.update(status='failed',error=repr(e))
            print(spec['key'],'FAILED',repr(e),flush=True)
        audit['datasets'].append(entry)
    audit['integrity_limits']=['The first three datasets are fixed sensors and provide no native mobile crowdsensing worker identities, trajectories, or voluntary participation masks. Their privacy and poisoning protocols are simulated overlays.','UJIIndoorLoc has real anonymous smartphone-contributor identifiers and timestamps, but controlled collection and incomplete user identities in validation do not establish natural continuous mobile trajectories or voluntary dropouts.','Fixed-station ground truth is not a population-level mobile crowd ground truth. Site-specific calibration and urban coverage claims require real MCS data.','Occupancy is a downstream sensing target; participant identity/privacy remain simulated.','Training-time privacy perturbations must not be reused as test perturbations. Attack identity choices and seed masks must be independently sampled.','Keep all preprocessing fit inside training split; future interpolation creates leakage and is forbidden for online completion claims.']
    (BASE/'resource_data_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# 本机资源与真实数据审计','',f"CPU: {cpu}; logical threads: {os.cpu_count()}; RAM: {audit['memory']['physical_gib']:.1f} GiB.",f"GPU: {audit['gpu_query'].get('nvidia_smi','unavailable')}",f"Python: {sys.executable}",'', 'Libraries: '+json.dumps(audit['libraries'],ensure_ascii=False),'']
    for d in audit['datasets']:
        lines += [f"## {d['title']}",'',f"Status: {d['status']}",f"Official source: {d['page']}",f"Archive: {d['download']}",f"DOI: {d['doi']}",f"License: {d['license']}",f"Original: {d['original_design']}",f"Use: {d['proposed_proxy']}",f"Leakage-safe split: {d['split']}",f"Archive SHA256: {d.get('raw_sha256','n/a')}",'']
    lines+=['## 必须保持的证据边界','']+['- '+s for s in audit['integrity_limits']]
    (BASE/'resource_data_audit.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__': main()
