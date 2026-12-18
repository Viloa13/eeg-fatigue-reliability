from pathlib import Path
import shutil
from seedvig_raw_local_features import load_all_raw_local_sessions
assert len(load_all_raw_local_sessions(.35,.70))==23
shutil.copyfile('artifacts/seedvig_week1/data_and_folds.json','data_and_folds.json')
