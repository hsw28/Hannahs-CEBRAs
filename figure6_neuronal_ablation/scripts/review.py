from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image
import csv,hashlib,tarfile
base=Path('figures')
checks=[]
for item in sorted(base.glob('*.svg')):
    t=ET.parse(item).findall('.//{*}text')
    assert t and item.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
    with Image.open(item.with_suffix('.png')) as img:img.verify()
    checks.append((item.stem,len(t)))
with tarfile.open('fig6-pilot.tar.gz') as a:
    assert 'manifests/full.csv' not in a.getnames()
    for name in a.getnames():
        assert a.extractfile(name).read()==Path(name).read_bytes()
with open('statistics/graphics.csv','w') as fp:
    csv.writer(fp).writerows([['figure','editable_svg_text_elements']]+checks)
print(len(checks),'plot sets verified')
