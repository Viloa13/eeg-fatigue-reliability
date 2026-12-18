from pathlib import Path
from zipfile import ZipFile,ZIP_STORED
import shutil
p=Path('artifacts/seedvig_full')
target=p/'full_outputs'
target.mkdir(exist_ok=True)
files=sorted((p/'net').glob('*.npz'))
assert len(files)==460
with ZipFile('artifacts/seedvig_week1/seedvig_sensitivity_results.zip','w',ZIP_STORED) as z:
    for f in files:
        if f.name.startswith(('loeo_primary_','loeo_regression_')):
            shutil.copyfile(f,target/f.name)
        else:z.write(f,f.name)
    assert len(z.namelist())==184
