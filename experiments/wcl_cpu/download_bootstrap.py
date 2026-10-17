"""Download pinned Linux/Python-3.10 CPU dependencies with resumable curl.

PyPI hashes verify mirror downloads. No remote project data is uploaded.
This is run on the Internet-connected workstation, then wheels go to Xeon.
"""
import concurrent.futures, hashlib, json, os, subprocess, sys
from pathlib import Path
from pip._internal.utils.compatibility_tags import get_supported
from pip._vendor.packaging.utils import parse_wheel_filename

DEST=Path('/tmp/wcl_cpu_wheels');DEST.mkdir(exist_ok=True)
REQS='''numpy==1.26.4 scipy==1.14.1 matplotlib==3.10.8 h5py==3.11.0
importlib-resources==6.4.5 absl-py==2.1.0 astunparse==1.6.3 flatbuffers==24.3.25
gast==0.4.0 google-pasta==0.2.0 libclang==18.1.1 ml-dtypes==0.3.2 opt-einsum==3.3.0
protobuf==4.25.3 setuptools==75.1.0 six==1.16.0 termcolor==2.4.0 typing-extensions==4.12.2
wrapt==1.14.1 tensorflow-io-gcs-filesystem==0.37.1 grpcio==1.66.2 tensorboard==2.15.2
tensorflow-estimator==2.15.0 keras==2.15.0 sionna==1.1.0 wheel==0.44.0
packaging==24.1 contourpy==1.3.0 cycler==0.12.1 fonttools==4.54.1 kiwisolver==1.4.7
pillow==11.0.0 pyparsing==3.2.0 python-dateutil==2.9.0.post0 zipp==3.20.2
requests==2.32.3 charset-normalizer==3.4.0 idna==3.10 urllib3==2.2.3 certifi==2024.8.30
markdown==3.7 werkzeug==3.0.4 markupsafe==2.1.5 tensorboard-data-server==0.7.2
google-auth-oauthlib==1.2.1 google-auth==2.35.0 requests-oauthlib==2.0.0 oauthlib==3.2.2
cachetools==5.5.0 pyasn1-modules==0.4.1 pyasn1==0.6.1 rsa==4.9'''.split()
TAGS=set(get_supported(version='310',platforms=['manylinux2014_x86_64','manylinux_2_17_x86_64','manylinux_2_28_x86_64','manylinux2010_x86_64','manylinux1_x86_64'],impl='cp',abis=['cp310']))

def download(req):
 name,version=req.split('==');meta=DEST/(name+'-'+version+'.json')
 if not meta.exists():
  for _ in range(3):
   r=subprocess.run(['curl','-fsSL','--connect-timeout','8','--max-time','30',f'https://pypi.org/pypi/{name}/{version}/json','-o',str(meta)+'.tmp'])
   if r.returncode==0:
    try:
     json.loads(Path(str(meta)+'.tmp').read_text());Path(str(meta)+'.tmp').replace(meta);break
    except Exception:pass
 if not meta.exists():return req,'metadata failed'
 z=json.loads(meta.read_text());chosen=[]
 for u in z['urls']:
  if not u['filename'].endswith('.whl'):continue
  try: tags=parse_wheel_filename(u['filename'])[3]
  except Exception:continue
  if TAGS.intersection(tags):chosen.append(u)
 if not chosen:return req,'no compatible wheel'
 u=sorted(chosen,key=lambda x:x['filename'])[0];dest=DEST/u['filename'];partial=Path(str(dest)+'.part');expected=u['digests']['sha256']
 if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==expected:return req,'cached'
 for attempt in range(6):
  host=['https://mirrors.aliyun.com/pypi','https://pypi.tuna.tsinghua.edu.cn','https://files.pythonhosted.org'][attempt%3]
  url=host+'/packages/'+u['url'].split('/packages/')[1]
  cmd=['curl','-fsSL','--connect-timeout','8','--max-time','90','--retry','1','-C','-','-o',str(partial),url]
  r=subprocess.run(cmd)
  if partial.exists() and partial.stat().st_size==u['size']:
   if hashlib.sha256(partial.read_bytes()).hexdigest()==expected:
    partial.replace(dest);return req,'OK'
   partial.rename(Path(str(partial)+'.bad'))
 return req,'download failed'

if __name__=='__main__':
 reqs=sys.argv[1:] or REQS
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  fs=[pool.submit(download,x) for x in reqs]
  for f in concurrent.futures.as_completed(fs):print(*f.result(),flush=True)
