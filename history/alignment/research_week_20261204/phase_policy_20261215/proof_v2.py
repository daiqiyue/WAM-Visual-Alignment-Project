from mbase import *
import subprocess
from PIL import Image
def main():
    check()
    tmp=Path(os.environ['TMPDIR'])
    subprocess.run(['pdftoppm','-scale-to','540','-png',str(F/'object_locations.pdf'),str(tmp/'p')],check=True)
    files=sorted(tmp.glob('p-*.png'))
    assert len(files)==8
    out=Image.new('RGB',(4*432,2*554),'#d0d7da')
    for i,p in enumerate(files):
        page=Image.open(p).convert('RGB')
        page.thumbnail((422,540))
        out.paste(page,(i%4*432+5,i//4*554+7))
    with (F/'proof_v2.png').open('xb')as f:out.save(f,format='PNG')
    print('PASS',code('proof_v2.png'))
if __name__=='__main__':main()